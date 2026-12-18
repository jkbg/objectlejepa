"""Copy-paste composites: transplant one whole object from one batch sample into another.

The donor is a peer of the same batch, so its views are already cropped and are going to be
encoded anyway -- the composite costs no extra forward pass, and the pasted object is an
object seen in two images, which is exactly what `gt_mask_align_l2` merges into one group.
"""
import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as TVF


# Fill for the rotation corners and the sub-1.0 scale ring in `_place_donor_view`, equal to
# the ImageNet mean the images are normalized with. Filled pixels are never *selected* -- the
# selection comes from the nearest-warped id map, which is 0 wherever fill applied -- but
# bilinear interpolation blends each output pixel from up to four source pixels, so along the
# contour of the warped support the selected RGB is already tinted toward the fill. Black
# would leave a halo around the paste, the one boundary cue the composite-level photometric
# draw exists to remove.
_AFFINE_FILL = [0.485, 0.456, 0.406]


def _shift_view(t, dy: int, dx: int):
    """Integer translation of the last two dims, dropping what falls outside the frame."""
    out = torch.zeros_like(t)
    H, W = t.shape[-2:]
    y0, y1 = max(0, dy), min(H, H + dy)
    x0, x1 = max(0, dx), min(W, W + dx)
    if y0 >= y1 or x0 >= x1:
        return out
    out[..., y0:y1, x0:x1] = t[..., y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return out


def _place_donor_view(img, ids, rng, *, flip_p, rotation_deg, scale_range, max_area_frac,
                      max_native_iou, min_kept_area_frac):
    """Similarity-transform one donor view's pixels and pasted-id map together.

    `img` (3, H, W) float, `ids` (H, W) long carrying the pasted id and 0 elsewhere. Returns
    `(img_w, ids_w)` in host coordinates, or None when too little of the object survives.

    Rotation and scale go through one `affine` call per tensor; the *placement* is then an
    integer shift rather than a translate argument inside that call, so the warped centroid is
    measured instead of derived and torchvision's rotation-sign convention cannot silently
    stop moving the paste. Bilinear for pixels, nearest for ids: an interpolated id would be a
    region that exists in no image.

    Without the transform the paste would land on the donor's own coordinates, keeping its ViT
    positional embedding and its cross-attention region bias -- the two views the alignment
    loss has to match would then differ only in context.
    """
    native = ids > 0
    if bool(rng.random() < flip_p):
        img = torch.flip(img, dims=[-1])
        ids = torch.flip(ids, dims=[-1])

    mask = ids > 0
    if not bool(mask.any()):
        return None
    H, W = ids.shape
    # Scale is capped so the warped object cannot cross the same area ceiling its unwarped
    # form was selected under: a 45%-of-frame object at 1.3x covers 76% of the host.
    area_frac = float(mask.float().mean())
    scale = float(rng.uniform(*scale_range))
    scale = min(scale, float(np.sqrt(max_area_frac / max(area_frac, 1e-6))))
    angle = float(rng.uniform(-rotation_deg, rotation_deg))

    kw = dict(angle=angle, translate=[0, 0], scale=scale, shear=[0.0, 0.0])
    img_w = TVF.affine(img, interpolation=InterpolationMode.BILINEAR, fill=_AFFINE_FILL, **kw)
    ids_w = TVF.affine(ids.unsqueeze(0), interpolation=InterpolationMode.NEAREST, **kw).squeeze(0)

    mask_w = ids_w > 0
    if not bool(mask_w.any()):
        return None
    ys, xs = torch.nonzero(mask_w, as_tuple=True)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    # Shift ranges that keep the warped bbox inside the frame; when it does not fit, the two
    # bounds cross and sorting them gives the range that keeps the frame covered instead.
    dy_lo, dy_hi = sorted((-y0, H - y1))
    dx_lo, dx_hi = sorted((-x0, W - x1))

    # Scored by overlap with where the object sat in the donor's own frame, not by distance:
    # that overlap *is* the positional match the transform exists to break, and a centroid
    # displacement large enough for a small object leaves a big one on most of its own patches.
    # Best of four draws, so a frame too tight to clear the threshold still gets the
    # least-overlapping placement available rather than an arbitrary one.
    best = None
    for _ in range(4):
        dy = int(rng.integers(dy_lo, dy_hi + 1))
        dx = int(rng.integers(dx_lo, dx_hi + 1))
        moved = _shift_view(mask_w, dy, dx)
        inter = float((moved & native).sum())
        union = float((moved | native).sum())
        iou = inter / union if union else 0.0
        if best is None or iou < best[0]:
            best = (iou, dy, dx)
        if iou <= max_native_iou:
            break
    _, dy, dx = best

    ids_w = _shift_view(ids_w, dy, dx)
    if float((ids_w > 0).float().mean()) < min_kept_area_frac:
        return None
    return _shift_view(img_w, dy, dx), ids_w


def paste_one_instance_per_host(batch, *, frac, min_area_frac, max_area_frac, flip_p,
                                rotation_deg, scale_range, max_native_iou,
                                min_kept_area_frac, paste_id, seed):
    """Paste one whole region from one batch sample into another, in place.

    A `frac` share of the batch are hosts and a disjoint share are donors, so a donor is never
    itself pasted into. The region is drawn from those covering `[min_area_frac,
    max_area_frac]` of the donor's view-0 frame: the floor keeps slivers above the model's
    presence gate, the ceiling stops a paste that would erase the host. It is drawn **once per
    (host, donor) pair and reused across all views** -- load-bearing, since `gt_mask_align_l2`
    has no matching step and relies on slot k meaning the same region in every view.

    Reads and writes `partition_<v>`, the id map the model consumes, under the pasted id
    `paste_id`, which the caller keeps disjoint from the host's own ids. `segmentation_<v>`,
    the clean GT the linear probe is scored against, is only *cleared* where the paste landed:
    those pixels belong to no host object, so they are unlabelled rather than mislabelled.

    Returns `(donor_idx (B,), donor_slot (B,))`, int64 and -1 outside hosts, so the host's slot
    `paste_id` corresponds to slot `donor_slot[host]` of sample `donor_idx[host]`.
    """
    view_sets = sorted(int(k.rsplit("_", 1)[1]) for k in batch
                       if k.startswith("image_") and k.rsplit("_", 1)[1].isdigit())
    B = batch[f"image_{view_sets[0]}"].shape[0]
    donor_idx = torch.full((B,), -1, dtype=torch.long)
    donor_slot = torch.full((B,), -1, dtype=torch.long)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(B)
    n_host = min(int(round(frac * B)), B // 2)
    hosts, donors = perm[:n_host], perm[n_host:2 * n_host]

    for i, j in zip(hosts.tolist(), donors.tolist()):
        dmax = max(int(batch[f"partition_{v}"][j].max()) for v in view_sets)
        if dmax < 1:
            continue
        # Eligibility is read off view 0 only: it is the frame the crop statistics were tuned
        # on, and a region chosen per view would break the alignment loss.
        p0 = batch[f"partition_{view_sets[0]}"][j, 0].numpy()
        area_frac = np.bincount(p0.ravel(), minlength=dmax + 1)[1:] / p0.size
        cand = np.nonzero((area_frac >= min_area_frac) & (area_frac <= max_area_frac))[0] + 1
        if len(cand) == 0:
            continue
        c = int(rng.choice(cand))
        lut = torch.zeros(dmax + 1, dtype=torch.long)
        lut[c] = paste_id

        placed = False
        for v in view_sets:
            donor_ids = lut[batch[f"partition_{v}"][j]]     # 0 outside the chosen region
            for view in range(donor_ids.shape[0]):
                out = _place_donor_view(
                    batch[f"image_{v}"][j, view], donor_ids[view], rng,
                    flip_p=flip_p, rotation_deg=rotation_deg, scale_range=scale_range,
                    max_area_frac=max_area_frac, max_native_iou=max_native_iou,
                    min_kept_area_frac=min_kept_area_frac)
                if out is None:
                    # Nothing left of the region in this view. Leave it un-pasted: the slot is
                    # simply absent there, which `slot_presence` already handles.
                    continue
                img_w, pasted = out
                sel = pasted > 0
                batch[f"partition_{v}"][i, view] = torch.where(
                    sel, pasted, batch[f"partition_{v}"][i, view])
                batch[f"image_{v}"][i, view] = torch.where(
                    sel.unsqueeze(0), img_w, batch[f"image_{v}"][i, view])
                seg = batch[f"segmentation_{v}"][i, view]
                batch[f"segmentation_{v}"][i, view] = torch.where(sel, torch.zeros_like(seg), seg)
                placed = True

        if placed:
            donor_idx[i] = j
            donor_slot[i] = c

    return donor_idx, donor_slot
