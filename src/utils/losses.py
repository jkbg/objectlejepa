import torch
import torch.nn.functional as F

from torch.distributed.nn import all_reduce as functional_all_reduce
from torch.distributed.nn import ReduceOp

import torch.distributed as dist


def all_reduce(x, op="SUM"):
    if dist.is_available() and dist.is_initialized():
        op = ReduceOp.__dict__[op.upper()]
        return functional_all_reduce(x, op)
    else:
        return x


def naive_sigreg_slot_proj_no_bg_loss(result_dict, knots=17):
    """SIGReg anti-collapse test on the projected slots, foreground only.

    The background slot (partition 0) is excluded from the Gaussianity test, to
    stay consistent with the foreground-only alignment loss (gt_mask_align_l2).
    """
    proj_slots = result_dict["proj_slots"][:, :, 1:]        # drop background slot
    slot_presence = result_dict["slot_presence"][:, :, 1:]

    t = torch.linspace(0, 3, knots, dtype=torch.float32).to(device=proj_slots.device)
    dt = 3 / (knots - 1)
    weights = torch.full((knots,), 2 * dt, dtype=torch.float32).to(device=proj_slots.device)
    weights[[0, -1]] = dt
    window = torch.exp(-t.square() / 2.0)
    weights = weights * window # knots

    N, V, K, D = proj_slots.shape
    proj = proj_slots.permute(1,0,2,3).reshape(V, N*K, D)  # [V, N*K, D]

    p = slot_presence # N, V, K
    p = p.permute(1,0,2).reshape(V, N*K) # V, N*K
    p_sum = p.sum(dim=-1, keepdim=True).clamp_min(1e-8) # V, 1

    g = torch.Generator(device=proj.device)
    g.manual_seed(result_dict.get("global_step", 0))
    A = torch.randn(proj.size(-1), 1024, device=proj.device, generator=g)
    A = A.div_(A.norm(p=2, dim=0))
    x_t = (proj @ A).unsqueeze(-1) * t

    p_exp = p.unsqueeze(-1).unsqueeze(-1)                        # [V, NK, 1, 1]
    cos_sum = (p_exp * x_t.cos()).sum(dim=1)  # [V, M, T]
    sin_sum = (p_exp * x_t.sin()).sum(dim=1)  # [V, M, T]

    if dist.is_initialized():
        cos_sum = all_reduce(cos_sum)
        sin_sum = all_reduce(sin_sum)
        p_sum = all_reduce(p_sum)

    cos_mean = cos_sum / p_sum.unsqueeze(-1)  # [V, M, T]
    sin_mean = sin_sum / p_sum.unsqueeze(-1)  # [V, M, T]

    err = (cos_mean - window).square() + sin_mean.square()       # [V, M, T]
    statistic = err @ weights                                    # [V, M]

    world_size = dist.get_world_size() if dist.is_initialized() else 1
    return statistic.mean() * N * world_size


def gt_mask_align_l2(result_dict):
    """Cross-view alignment of the projected slots, foreground only.

    Pulls every present view of an object toward that object's mean over the
    views it appears in. A pasted object is one object seen in two images -- the
    host's slot `paste_slot` and the donor's own slot -- so those views join a
    single group and are averaged together with every native object. The
    cross-image signal therefore needs no weight of its own: its strength is set
    by how many composites the batch carries.

    Objects present in fewer than 2 views, counted over the merged group, are
    excluded from both the numerator and the denominator, so a singleton (whose
    mean equals itself, contributing 0 to the numerator) does not drag the loss
    level around with the per-batch fraction of singletons. With no composites
    every group is a singleton group and this is the plain per-object mean.
    """
    proj_slots = result_dict["proj_slots"]
    slot_presence = result_dict["slot_presence"]

    slots = proj_slots[:, :, 1:]               # (N, V, K, D)  background slot dropped
    presence = slot_presence[:, :, 1:]         # (N, V, K)
    N, V, K, D = slots.shape

    slot_sum = (slots * presence.unsqueeze(-1)).sum(dim=1)                # (N, K, D)
    slot_count = presence.sum(dim=1)                                      # (N, K)

    # One group per (sample, slot); then each host's pasted slot joins its donor's group.
    # Hosts and donors are a disjoint bijection, so a group is a pair and never a chain.
    group = torch.arange(N * K, device=slots.device).view(N, K)
    donor_idx = result_dict.get("paste_donor_idx", None)
    if donor_idx is not None:
        # A host is only recorded once its paste has landed, so both ids are present in this
        # batch's masks and therefore inside the slot axis K was derived from. The -1 drops
        # the background channel already sliced off above.
        host_n = torch.nonzero(donor_idx >= 0, as_tuple=True)[0]
        group[host_n, result_dict["paste_slot"] - 1] = group[
            donor_idx[host_n], result_dict["paste_donor_slot"][host_n] - 1]

    flat_group = group.reshape(-1)
    group_sum = torch.zeros(N * K, D, dtype=slot_sum.dtype, device=slots.device)
    group_sum.index_add_(0, flat_group, slot_sum.reshape(N * K, D))
    group_count = torch.zeros(N * K, dtype=slot_count.dtype, device=slots.device)
    group_count.index_add_(0, flat_group, slot_count.reshape(-1))

    # Scatter the group statistics back onto every (sample, slot) that belongs to the group.
    count = group_count[flat_group].view(N, K)                            # (N, K)
    mean = (group_sum / group_count.clamp(min=1).unsqueeze(-1))[flat_group].view(N, K, D)

    multi_view = (count >= 2).to(presence.dtype)                          # (N, K)
    effective_presence = presence * multi_view.unsqueeze(1)               # (N, V, K)

    diff_sq = (slots - mean.unsqueeze(1)).pow(2).mean(dim=-1)             # (N, V, K)
    diff_sq = diff_sq * effective_presence

    total = effective_presence.sum().clamp(min=1)
    return diff_sq.sum() / total


def patch_infonce_loss(
    result_dict,
    feature_key: str = "infonce_proj_feature_maps",
    temperature: float = 0.1,
    assign_threshold: float = 0.5,
    eps: float = 1e-8,
):
    """Within-view supervised-contrastive (InfoNCE) loss on patch embeddings.

    Pulls together patches of the same foreground instance and pushes apart
    patches of different instances — purely *within a single view* (each (sample,
    view) slice is its own contrastive problem). Cross-view negatives are
    deliberately excluded: instance separation is about telling co-occurring
    objects apart in the same image, and cross-view alignment is already handled
    by the slot/cross-view losses.

    Patch -> instance assignment is hard: patch p belongs to instance k iff
    `argmax_k seg_down[p] == k` and that max occupancy `> assign_threshold`
    (default 0.5, i.e. the patch is majority-owned by k). Patches whose top
    occupancy is below the threshold are *unassigned*. Anchors and positives are
    foreground core patches only (partition index >= 1). Negatives are every
    other patch in the same view — other foreground instances, background
    (partition 0), and unassigned patches alike (the "~mask" set).

    For an anchor i in instance k, with L2-normalized embeddings z and A(i) =
    all other patches in the view, P(i) = same-instance patches (excl. i):

        L_i = -1/|P(i)| * sum_{p in P(i)} log exp(z_i·z_p/τ)
                                              / sum_{a in A(i)} exp(z_i·z_a/τ)

    The denominator runs over all other patches (positives + negatives), the
    standard SupCon form. Per (sample, view) the anchor losses are averaged, then
    averaged across all (sample, view) slices holding >=1 foreground instance
    with >=2 core patches (an anchor needs at least one positive partner). All
    qualifying patches are used (no subsampling); the within-view patch count is
    small enough that the per-slice P×P similarity matrix is cheap.

    Reads, per view index idx:
        f"{feature_key}_{idx}": (N, V, D, H, W)  per-patch contrastive embeddings
        f"seg_down_{idx}":      (N, V, K, H, W)  soft per-object occupancy
    """
    view_indices = sorted({
        k.rsplit("_", 1)[-1]
        for k in result_dict
        if k.startswith(feature_key + "_")
    })
    if not view_indices:
        raise ValueError(
            f"No `{feature_key}_*` keys found in result_dict. "
            "patch_infonce requires use_infonce_proj=True."
        )

    slice_losses = []
    for idx in view_indices:
        feat = result_dict[f"{feature_key}_{idx}"]   # (N, V, D, H, W)
        seg = result_dict[f"seg_down_{idx}"]          # (N, V, K, H, W)
        N, V, D, H, W = feat.shape
        K = seg.shape[2]
        B = N * V
        P = H * W

        # (B, P, D) embeddings, L2-normalized so the dot product is a cosine.
        z = feat.reshape(B, D, P).transpose(1, 2)                     # (B, P, D)
        z = F.normalize(z, dim=-1, eps=eps)

        # Hard assignment: top occupancy and its partition per patch.
        seg_bp = seg.reshape(B, K, P).transpose(1, 2)                 # (B, P, K)
        assign_val, assign_idx = seg_bp.max(dim=-1)                   # (B, P), (B, P)
        assigned = assign_val > assign_threshold                     # (B, P)
        is_fg = assigned & (assign_idx >= 1)                          # anchor/positive set

        # Label per patch: instance id where assigned, else -1 (unassigned).
        # Only foreground rows are used as anchors, so background (label 0) and
        # unassigned (-1) never spawn positive pairs; they act as negatives only.
        label = torch.where(assigned, assign_idx, torch.full_like(assign_idx, -1))

        sim = torch.matmul(z, z.transpose(-1, -2)) / temperature      # (B, P, P)
        not_self = ~torch.eye(P, device=sim.device, dtype=torch.bool)  # (P, P)

        # Stable log-softmax over A(i) = all patches except self. Subtract the
        # row max (detached) for stability, then zero the self term out of the
        # denominator sum — avoids the -inf*0=NaN that masking sim to -inf causes.
        sim_max = sim.max(dim=-1, keepdim=True).values.detach()
        logits = sim - sim_max                                        # <= 0, so exp is safe
        exp_logits = torch.exp(logits) * not_self.unsqueeze(0)        # drop self from denom
        log_prob = logits - torch.log(exp_logits.sum(dim=-1, keepdim=True) + eps)  # (B, P, P), finite

        # Positives: same instance label, off-diagonal. Restricted to fg anchor
        # rows below, so cross-pairs of background/unassigned never count.
        same = label.unsqueeze(2) == label.unsqueeze(1)              # (B, P, P)
        pos_mask = (same & not_self.unsqueeze(0)).to(log_prob.dtype)  # (B, P, P)
        pos_count = pos_mask.sum(dim=-1)                              # (B, P)

        valid_anchor = is_fg & (pos_count > 0)                       # (B, P)
        pos_log_prob = (log_prob * pos_mask).sum(dim=-1)             # (B, P)
        loss_per_anchor = -pos_log_prob / pos_count.clamp(min=1)     # (B, P)

        # Per-slice mean over its valid anchors, then keep slices with any.
        loss_per_anchor = loss_per_anchor * valid_anchor             # zero out non-anchors
        anchor_count = valid_anchor.sum(dim=-1)                       # (B,)
        has_anchor = anchor_count > 0
        if has_anchor.any():
            slice_mean = loss_per_anchor.sum(dim=-1)[has_anchor] / anchor_count[has_anchor].to(loss_per_anchor.dtype)
            slice_losses.append(slice_mean)

    if not slice_losses:
        anchor = result_dict[f"{feature_key}_{view_indices[0]}"]
        return anchor.sum() * 0.0
    return torch.cat(slice_losses).mean()


loss_func_dict = {
    "naive_sigreg_slot_proj_no_bg": naive_sigreg_slot_proj_no_bg_loss,
    "gt_mask_align_l2": gt_mask_align_l2,
    "patch_infonce": patch_infonce_loss,
}
