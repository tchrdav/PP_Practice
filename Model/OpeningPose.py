"""Pose окна: шесть точек границы и центр C; обучение и оценка без цели A."""

from pathlib import Path
import json
import math

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, SequentialSampler

from .cvat_dataset import CvatDataset, _image_layout, _transform_boxes, _collate
from .Train import (TrainableYolo26n, _load_inference_weights, _detection_terms,
                    _run_epoch, _pose_matches, _save_checkpoint)
from .OpeningGeometry import fit_opening_ellipse, ellipse_curve

POINT_NAMES = tuple(f'opening_{i}' for i in range(1, 7)) + ('opening_center',)
POINT_COUNT = 7
VISIBILITY_WEIGHT = 0.1


class OpeningPoseDataset(CvatDataset):
    """Читает семь COCO keypoints; visibility=0 исключает координату из loss."""

    def __init__(self, root, split, *, class_names, input_size=(352, 640)):
        super().__init__(root, split, class_names=class_names, input_size=input_size)
        self._keypoints = []
        for (_, size, objects), annotations in zip(self.samples, self._sample_annotations, strict=True):
            layout = _image_layout(size, input_size)
            boxes, _, keep = _transform_boxes(objects, size, layout, input_size)
            visible = [ann for ann, k in zip(annotations, keep, strict=True) if k]
            boxes = boxes[keep].numpy()
            targets = np.zeros((len(visible), POINT_COUNT, 2), np.float32)
            valid = np.zeros((len(visible), POINT_COUNT), bool)
            references = np.zeros_like(targets)
            height, width = size; sw, sh, dx, dy = layout
            scale = np.array([sw / width, sh / height], np.float32)
            for index, (ann, box) in enumerate(zip(visible, boxes, strict=True)):
                raw = np.asarray(ann.get('keypoints', []), np.float32)
                if raw.shape != (POINT_COUNT * 3,) or not np.isfinite(raw).all():
                    raise ValueError(f"Объект {ann.get('id')}: нужны 6 точек границы и центр C.")
                points = raw.reshape(POINT_COUNT, 3)
                coordinates = points[:, :2] * scale + [dx, dy]
                references[index] = coordinates
                mask = (points[:, 2] > 0) & (coordinates >= 0).all(1) & (coordinates < input_size[::-1]).all(1)
                targets[index, mask] = (coordinates[mask] - box[:2]) / (box[2:] - box[:2])
                valid[index] = mask
            self._keypoints.append((torch.from_numpy(targets), torch.from_numpy(valid), references))

    def __getitem__(self, index):
        image, boxes, labels = super().__getitem__(index)
        targets, valid, _ = self._keypoints[index]
        return image, boxes, labels, targets, valid

    def reference_keypoints(self, index):
        return self._keypoints[index][2]


def _collate_opening(samples):
    images, boxes, labels = _collate([sample[:3] for sample in samples])
    targets = torch.zeros((*labels.shape, POINT_COUNT, 2), dtype=torch.float32)
    valid = torch.zeros((*labels.shape, POINT_COUNT), dtype=torch.bool)
    for index, (_, _, _, points, mask) in enumerate(samples):
        targets[index, :len(points)] = points
        valid[index, :len(mask)] = mask
    return images, boxes, labels, targets, valid


def make_opening_loader(dataset_dir, split, batch_size, device, *, class_names,
                        input_size=(352, 640), workers=0):
    return DataLoader(
        OpeningPoseDataset(dataset_dir, split, class_names=class_names, input_size=input_size),
        batch_size=batch_size, shuffle=split == 'train', collate_fn=_collate_opening,
        num_workers=workers, persistent_workers=workers > 0,
        pin_memory=device.type == 'cuda',
    )


class OpeningPoseYolo26n(TrainableYolo26n):
    """Предсказывает рамку, класс и семь троек [x,y,логит пригодности]."""

    point_count = POINT_COUNT
    point_parameters = POINT_COUNT * 3

    def __init__(self, class_names):
        super().__init__(class_names)
        self.pose_heads = nn.ModuleList(nn.Sequential(
            nn.Conv2d(channels, 24, 1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1, groups=24), nn.SiLU(),
            nn.Conv2d(24, self.point_parameters, 1),
        ) for channels in (64, 128, 256))
        phase = torch.arange(6) * math.pi / 3 - math.pi / 2
        initial = torch.zeros(POINT_COUNT, 3)
        initial[:6, 0] = 0.5 + 0.43 * phase.cos()
        initial[:6, 1] = 0.5 + 0.43 * phase.sin()
        initial[6, :2] = 0.5
        initial[:, 2] = 2.0
        with torch.no_grad():
            for head in self.pose_heads:
                head[-1].weight.mul_(0.1)
                head[-1].bias.copy_(initial.flatten())

    def raw(self, images):
        features = self._features(images)
        distances, logits = self.head.raw(features)
        points = torch.cat([head(feature).flatten(2) for head, feature in
                            zip(self.pose_heads, features)], dim=2).transpose(1, 2)
        return distances, logits, points

    def decode(self, distances, logits, points):
        detections, anchors = self.head._decode_with_anchors(distances.float(), logits.float())
        indices = anchors.unsqueeze(-1).expand(-1, -1, self.point_parameters)
        chosen = points.float().gather(1, indices).reshape(*anchors.shape, POINT_COUNT, 3)
        start = detections[..., :2].unsqueeze(-2)
        size = (detections[..., 2:4] - detections[..., :2]).clamp_min(0.001).unsqueeze(-2)
        coordinates = start + chosen[..., :2] * size
        return detections, coordinates, chosen[..., 2].sigmoid()

    @torch.no_grad()
    def initialize_from_best(self, weights_path):
        """Переносит общие веса; несовместимый выход старой A не загружается."""
        weights = dict(_load_inference_weights(weights_path, self.class_names))
        for name, value in self.state_dict().items():
            if name.startswith('pose_heads.') and (name not in weights or weights[name].shape != value.shape):
                weights[name] = value
        if 'stem.0.conv.weight' in weights:
            self._load_fused_weights(weights)
        else:
            self.load_state_dict(weights, strict=True)


def _opening_batch_loss(model, predictions, targets):
    distances, logits, raw_points = predictions
    boxes, labels, expected, valid = targets
    detection, class_loss, box_loss, matched = _detection_terms(model.head, distances, logits, boxes, labels)
    indices = matched.unsqueeze(-1).expand(-1, -1, model.point_parameters)
    chosen = raw_points.float().gather(1, indices).reshape(*matched.shape, POINT_COUNT, 3)
    objects = labels >= 0
    valid = valid & objects.unsqueeze(-1)
    errors = F.smooth_l1_loss(chosen[..., :2], expected, reduction='none').mean(-1)
    point_loss = (errors * valid).sum() / valid.sum().clamp_min(1)
    visibility = F.binary_cross_entropy_with_logits(chosen[..., 2], valid.float(), reduction='none')
    visibility_loss = (visibility * objects.unsqueeze(-1)).sum() / (objects.sum() * POINT_COUNT).clamp_min(1)
    return (detection + point_loss + VISIBILITY_WEIGHT * visibility_loss,
            class_loss, box_loss, point_loss, visibility_loss)


def run_opening_epoch(model, loader, device, amp_dtype, *, optimizer=None,
                      scaler=None, progress=None):
    return _run_epoch(
        model, loader, device, amp_dtype, _opening_batch_loss,
        ('loss', 'class_loss', 'box_loss', 'point_loss', 'visibility_loss'),
        optimizer=optimizer, scaler=scaler, progress=progress,
    )


def save_opening_best(model, path, *, epoch, val_loss):
    path = Path(path).resolve(); path.parent.mkdir(parents=True, exist_ok=True)
    _save_checkpoint(dict(weights=model.inference_weights(), class_names=model.class_names,
                          epoch=int(epoch), val_loss=float(val_loss),
                          keypoint_names=POINT_NAMES), path)


def load_opening_model(path, device, *, class_names, fuse=False):
    weights = _load_inference_weights(path, class_names)
    if weights.get('pose_heads.0.4.weight', torch.empty(0)).shape[0] != POINT_COUNT * 3:
        raise ValueError('Выбранные веса не относятся к Pose: 6 точек границы + центр C.')
    model = OpeningPoseYolo26n(class_names)
    fused_weights = 'stem.0.conv.weight' in weights
    if fused_weights and not fuse:
        model._load_fused_weights(weights)
    elif not fused_weights:
        model.load_state_dict(weights, strict=True)
    model.eval()
    if fuse:
        from .yolo26n import _Conv
        from torch.nn.utils.fusion import fuse_conv_bn_eval
        for block in model.modules():
            if isinstance(block, _Conv):
                conv, norm = block.conv
                block.conv = conv if fused_weights else fuse_conv_bn_eval(conv, norm)
        if fused_weights:
            model.load_state_dict(weights, strict=True)
    return model.to(device)


def _point_metrics(errors, eligible, tolerances):
    values = np.asarray(errors, float)
    finite = values[np.isfinite(values[:, 0])] if len(values) else np.empty((0, 2))
    px, relative = finite[:, 0], finite[:, 1]
    summary = dict(eligible=int(eligible), matched=len(finite), missed=int(eligible-len(finite)),
                   MAE_px=float(px.mean()) if len(px) else None,
                   median_px=float(np.median(px)) if len(px) else None,
                   P95_px=float(np.percentile(px, 95)) if len(px) else None,
                   MAE_relative=float(relative.mean()) if len(px) else None)
    all_curve = [float(np.sum(relative <= t) / eligible) if eligible else None for t in tolerances]
    found_curve = [float(np.mean(relative <= t)) if len(relative) else None for t in tolerances]
    return summary, all_curve, found_curve


@torch.inference_mode()
def evaluate_opening_pose(path, loader, device, threshold=0.25, *, class_names,
                          point_threshold=0.5, tolerances=None, progress=None):
    """PCK границы и C с пропусками; пригодность эллипса не равна 3D-точности."""
    if not isinstance(loader.sampler, SequentialSampler):
        raise ValueError('Для оценки нужен последовательный val/test loader.')
    if not 0 <= threshold <= 1 or not 0 <= point_threshold <= 1:
        raise ValueError('Пороги должны находиться в диапазоне 0–1.')
    tolerances = np.linspace(0, 0.5, 51) if tolerances is None else np.asarray(tolerances, float)
    if not len(tolerances) or not np.isfinite(tolerances).all() or (tolerances < 0).any():
        raise ValueError('Нужны конечные неотрицательные допуски.')
    model = load_opening_model(path, device, class_names=class_names)
    records = []; boundary_errors = []; center_errors = []; window_errors = []
    keypoint_errors = [[] for _ in POINT_NAMES]
    observations = [[] for _ in class_names]; totals = np.zeros(len(class_names), int)
    predicted_count = hits = image_index = 0
    ellipse_eligible = ellipse_valid = 0
    dataset = loader.dataset
    for images, boxes, labels, _, point_valid in loader:
        predictions, points, confidence = model.decode(*model.raw(images.to(device).float().div_(255)))
        predictions, points, confidence = predictions.cpu(), points.cpu(), confidence.cpu()
        if not all(torch.isfinite(x).all() for x in [predictions, points, confidence]):
            raise FloatingPointError('Pose выдала неконечные координаты или оценки.')
        for batch_index, predicted in enumerate(predictions):
            present = labels[batch_index] >= 0
            gt_boxes = boxes[batch_index][present]; gt_labels = labels[batch_index][present]
            matched = _pose_matches(predicted, gt_boxes, gt_labels)
            selected = predicted[:, 4].numpy() >= threshold
            predicted_count += int(selected.sum()); hits += int(((matched >= 0) & selected).sum())
            totals += np.bincount(gt_labels.numpy(), minlength=len(class_names))
            for row, target in zip(predicted, matched):
                observations[int(row[5])].append((float(row[4]), target >= 0))
            path_frame, _, _ = dataset.samples[image_index]
            refs = dataset.reference_keypoints(image_index)
            annotations = dataset._sample_annotations[image_index]
            if len(annotations) != len(gt_boxes):
                raise ValueError('После подготовки исчезла рамка: требуется явное сопоставление аннотаций.')
            for target, (ann, reference) in enumerate(zip(annotations, refs, strict=True)):
                valid = point_valid[batch_index, target].numpy()
                candidates = np.flatnonzero((matched == target) & selected)
                is_matched = bool(len(candidates))
                diagonal = max(float(torch.linalg.vector_norm(gt_boxes[target, 2:] - gt_boxes[target, :2])), 0.001)
                error = np.full(POINT_COUNT, np.inf)
                usable = np.zeros(POINT_COUNT, bool)
                predicted_points = predicted_confidence = None
                if is_matched:
                    index = int(candidates[0]); predicted_points = points[batch_index, index].numpy()
                    predicted_confidence = confidence[batch_index, index].numpy()
                    usable = valid & (predicted_confidence >= point_threshold)
                    error[usable] = np.linalg.norm(predicted_points[usable] - reference[usable], axis=1)
                for k in np.flatnonzero(valid[:6]):boundary_errors.append([error[k], error[k] / diagonal])
                if valid[6]:center_errors.append([error[6], error[6] / diagonal])
                # В знаменатель каждой точки входят все её пригодные эталоны, включая пропуски.
                for k in np.flatnonzero(valid):
                    keypoint_errors[k].append([error[k], error[k] / diagonal])
                gt_ellipse = valid[:6].sum() >= 5
                if gt_ellipse:
                    ellipse_eligible += 1
                    window_errors.append(float(np.max(error[:6][valid[:6]]) / diagonal))
                    if is_matched:
                        try:
                            fitted = fit_opening_ellipse(predicted_points[:6], predicted_confidence[:6] >= point_threshold)
                            if fitted['radial_residual'] <= 0.15:ellipse_valid += 1
                        except (ValueError, np.linalg.LinAlgError, cv2.error):pass
                finite = error[:6][np.isfinite(error[:6])]
                records.append(dict(sample_index=image_index, annotation_id=ann['id'],
                    image=path_frame.relative_to(dataset.root).as_posix(),color=class_names[int(gt_labels[target])],
                    reference_box=gt_boxes[target].tolist(),reference_keypoints=reference.tolist(),
                    valid_keypoints=valid.tolist(),matched=is_matched,
                    predicted_keypoints=predicted_points.tolist() if is_matched else None,
                    point_confidence=predicted_confidence.tolist() if is_matched else None,
                    errors_px=[float(v) if math.isfinite(v) else None for v in error],
                    boundary_mean_error_px=float(finite.mean()) if len(finite) else None))
            image_index += 1
        if progress is not None:progress(image_index, len(dataset))
    aps = []; per_class = []; detection_curves = []
    recall_grid = np.linspace(0, 1, 101)
    for class_name, rows, total in zip(class_names, observations, totals):
        rows = sorted(rows, key=lambda row: row[0], reverse=True)
        scores = np.asarray([r[0] for r in rows], float)
        correct = np.asarray([r[1] for r in rows], float)
        interpolated = None
        if total:
            recall = correct.cumsum() / total
            precision = correct.cumsum() / np.arange(1, len(correct)+1)
            interpolated = np.array([precision[recall >= t].max(initial=0) for t in recall_grid])
            aps.append(float(interpolated.mean()))
        selected = scores >= threshold
        class_hits = int(correct[selected].sum())
        class_predictions = int(selected.sum())
        per_class.append(dict(class_name=class_name, objects=int(total), TP=class_hits,
            FP=class_predictions-class_hits, FN=int(total)-class_hits,
            Precision=class_hits/max(class_predictions, 1), Recall=class_hits/max(int(total), 1),
            AP50=float(interpolated.mean()) if interpolated is not None else None))
        detection_curves.append(dict(class_name=class_name, recall=recall_grid.tolist(),
            precision=interpolated.tolist() if interpolated is not None else None))
    boundary, pck, conditional = _point_metrics(boundary_errors, len(boundary_errors), tolerances)
    center, center_pck, _ = _point_metrics(center_errors, len(center_errors), tolerances)
    metrics = dict(frames=image_index,objects=int(totals.sum()),threshold=threshold,point_threshold=point_threshold,
        Precision=hits/max(predicted_count,1),Recall=hits/max(int(totals.sum()),1),mAP50=float(np.mean(aps)) if aps else 0.,
        TP=hits,FP=predicted_count-hits,FN=int(totals.sum())-hits,boundary=boundary,center=center,
        ellipse_eligible=ellipse_eligible,ellipse_valid=ellipse_valid,
        ellipse_valid_fraction=ellipse_valid/max(ellipse_eligible,1))
    curve = dict(tolerances=tolerances.tolist(),boundary_PCK_all=pck,boundary_PCK_matched=conditional,
                 center_PCK_all=center_pck,
                 window_PCK_all=[float(np.mean(np.asarray(window_errors) <= t)) if window_errors else None for t in tolerances])
    per_keypoint = []
    for index, (name, errors) in enumerate(zip(POINT_NAMES, keypoint_errors)):
        summary, point_pck, _ = _point_metrics(errors, len(errors), tolerances)
        per_keypoint.append(dict(name=name, label='C' if index == 6 else str(index+1),
                                 **summary, PCK_all=point_pck))
    return dict(metrics=metrics, curve=curve, records=records,
                per_class=per_class, detection_curves=detection_curves, per_keypoint=per_keypoint)


def draw_opening_points(frame, points, usable=None, *, y_offset=0):
    """Рисует шесть точек границы и отдельный центр; замаскированные скрыты."""
    points = np.asarray(points, float).reshape(POINT_COUNT, 2).copy();points[:, 1] += y_offset
    usable = np.ones(POINT_COUNT, bool) if usable is None else np.asarray(usable, bool)
    for first, second in [(0,3),(1,4),(2,5)]:
        if usable[first] and usable[second] and np.isfinite(points[[first,second]]).all():
            cv2.line(frame,tuple(np.rint(points[first]).astype(int)),tuple(np.rint(points[second]).astype(int)),(220,220,220),1)
    for k, point in enumerate(points):
        if not usable[k] or not np.isfinite(point).all():continue
        xy=tuple(np.rint(point).astype(int));color=(0,210,255) if k==6 else (255,170,0)
        cv2.circle(frame,xy,3,color,-1);cv2.putText(frame,'C' if k==6 else str(k+1),(xy[0]+4,xy[1]-3),cv2.FONT_HERSHEY_SIMPLEX,.35,color,1)
    try:
        e=fit_opening_ellipse(points[:6],usable[:6])
        if e['radial_residual']<=.15:cv2.polylines(frame,[np.rint(ellipse_curve(e)).astype(np.int32)],True,(40,200,40),1)
    except (ValueError,np.linalg.LinAlgError,cv2.error):pass


@torch.inference_mode()
def compare_opening_sample(model, sample, threshold=.25, point_threshold=.5):
    from .Inference import draw_boxes
    image, boxes, labels, expected, valid = sample
    rgb=image.permute(1,2,0).numpy();reference=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR);predicted=reference.copy()
    draw_boxes(reference, boxes.numpy(), labels.numpy(), model.class_names)
    for box,points,mask in zip(boxes,expected,valid):
        xy=box[:2]+points*(box[2:]-box[:2]);draw_opening_points(reference,xy.numpy(),mask.numpy())
    device=next(model.parameters()).device
    detections,points,confidence=model.decode(*model.raw(image[None].to(device).float().div_(255)))
    rows = detections[0].cpu().numpy(); selected = rows[:, 4] >= threshold
    draw_boxes(predicted, rows[selected, :4], rows[selected, 5], model.class_names, rows[selected, 4])
    for p,c in zip(points[0].cpu().numpy()[selected],confidence[0].cpu().numpy()[selected]):
        draw_opening_points(predicted,p,c>=point_threshold)
    return cv2.cvtColor(reference,cv2.COLOR_BGR2RGB),cv2.cvtColor(predicted,cv2.COLOR_BGR2RGB)


@torch.inference_mode()
def _render_opening_frame(model, image, frame, threshold, y_offset=0):
    detections, points, confidence = model.decode(*model.raw(image))
    count=0
    for row,p,c in zip(detections[0].cpu().numpy(),points[0].cpu().numpy(),confidence[0].cpu().numpy()):
        if row[4]<threshold:continue
        box=np.rint(row[:4]).astype(int);box[[1,3]]+=y_offset
        cv2.rectangle(frame,tuple(box[:2]),tuple(box[2:]),(0,180,255),1)
        draw_opening_points(frame,p,c>=.5,y_offset=y_offset);count+=1
    return count


def write_opening_video(model, source, destination, threshold=.25, *, progress=None):
    from .Inference import write_annotated_video
    return write_annotated_video(model,source,destination,threshold,progress=progress,render_frame=_render_opening_frame)


class OpeningExportHead(nn.Module):
    output_names=('box_distances','class_probabilities','opening_points','point_confidence')

    def __init__(self,model):super().__init__();self.detector=model

    def forward(self,images):
        distances,logits,raw=self.detector.raw(images)
        points=raw.reshape(raw.shape[0],raw.shape[1],POINT_COUNT,3)
        return tuple(v.transpose(1,2).contiguous() for v in
                     (distances,logits.sigmoid(),points[...,:2].flatten(-2),points[...,2].sigmoid()))


def export_opening_onnx(weights_path,destination,class_names):
    from .Export import _export_onnx
    model=load_opening_model(weights_path,torch.device('cpu'),class_names=class_names)
    return _export_onnx(OpeningExportHead(model),destination,
                       dict(keypoint_names=json.dumps(POINT_NAMES),center_index='6',
                            opening_points='x1,y1,...,x6,y6,cx,cy in bbox-relative units'))
