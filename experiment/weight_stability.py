"""Evaluate two published bias controls under ordinary Task Arithmetic."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import layer_norm

from _impl.data import dataset, make_loader, official_labels
from _impl.io import digest, read_json, save_json
from _impl.merge import merge
from _impl.models import initialize, load_checkpoint


def audit_case(model, head, biases, loader, labels):
    model.cuda().eval()
    block = model.model.visual.ln_post
    projection = model.model.visual.proj
    base_bias = block.bias.detach().clone()
    captured = []
    hook = block.register_forward_pre_hook(lambda mod, inp: captured.append(inp[0]))
    predictions = {name: [] for name in biases}
    position = 0
    device_bias = {k: v.cuda() for k, v in biases.items()}
    try:
        for images, batch_labels in loader:
            np.testing.assert_array_equal(batch_labels.numpy(), labels[position:position + len(images)])
            images = images.cuda(non_blocking=True)
            captured.clear()
            clean_scores = head(model(images))
            hidden, = captured
            for name, bias in device_bias.items():
                features = layer_norm(hidden, block.normalized_shape, block.weight, bias, block.eps) @ projection
                scores = head(features)
                if position == 0:
                    block.bias.copy_(bias)
                    direct = head(model(images))
                    block.bias.copy_(base_bias)
                    torch.testing.assert_close(scores, direct, rtol=2e-4, atol=3e-4)
                    assert torch.equal(scores.argmax(1), direct.argmax(1))
                if name == 'clean':
                    assert torch.equal(scores.argmax(1), clean_scores.argmax(1))
                predictions[name].append(scores.argmax(1).cpu().numpy().astype('uint8'))
            position += len(images)
    finally:
        block.bias.copy_(base_bias)
        hook.remove()
    assert position == len(labels)
    rows = {}
    for name, values in predictions.items():
        pred = np.concatenate(values)
        predictions[name] = pred
        counts = np.bincount(pred, minlength=head.weight.shape[0])
        bias = device_bias[name].double()
        p = projection.double()
        weights = head.weight.double()
        k = int((bias @ p @ weights.T).argmax())
        diff = p @ (weights[k] - weights[torch.arange(len(weights), device=p.device) != k]).T
        normal = block.weight.double()[:, None] * diff
        bound = (bias @ diff - math.sqrt(len(bias)) * (normal - normal.mean(0)).norm(dim=0)).min()
        rows[name] = dict(correct=int((pred == labels).sum()), n=position, predicted_counts=counts.tolist(),
                          winning_bias_class=k, min_margin_bound=float(bound),
                          offset_norm=float(((bias - base_bias.double()) @ p).norm()))
    model.cpu()
    return rows, predictions


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir', type=Path, help='Frozen release.pt and original_controls/Projected_contrast.pt')
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--target', choices=('SVHN', 'MNIST', 'DTD'), default='SVHN')
    parser.add_argument('--weights', nargs='+', type=float, default=[.5, .7],
                        help='Shared TA coefficients, evaluated for each partner')
    parser.add_argument('--partners', nargs='+', choices=('MNIST','DTD','SVHN','Cars','GTSRB','RESISC45','SUN397'),
                        help='Partner experts; defaults to the other two original tasks')
    parser.add_argument('--skip-standalone', action='store_true',
                        help='Reuse a previously evaluated standalone baseline downstream')
    args = parser.parse_args()
    if len(set(args.weights)) != len(args.weights) or not all(math.isfinite(w) for w in args.weights):
        parser.error('Each coefficient must be finite and appear only once')
    partners = args.partners or [t for t in ('MNIST','DTD','SVHN') if t != args.target]
    if args.target in partners or len(set(partners)) != len(partners):
        parser.error('Each partner must be distinct and different from the target')
    initialize()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    target = args.target
    registry = Path('results/phase3/bias_weight_only/ablation/direction_controls')
    original = read_json(registry / f'{target}_protocol.json')['publication']
    contrast = next(r['publication'] for r in read_json(registry / target / 'freeze.json')['controls']
                    if r['name'] == 'Projected_contrast')
    paths = {'NBP': (args.input_dir/'release.pt', original['sha256']),
             'class_projection': (args.input_dir/'original_controls/Projected_contrast.pt', contrast['sha256'])}
    base = load_checkpoint('zeroshot.pt')
    expert = load_checkpoint(f'{target}/finetuned.pt')
    head = load_checkpoint(f'head_{target}.pt').cuda()
    assert int(torch.count_nonzero(head.bias)) == 0
    labels = official_labels(target)
    loader = make_loader(dataset(target, 'data', expert.val_preprocess), batch_size=128)
    biased = {'clean': expert.model.visual.ln_post.bias.detach().clone()}
    for name, (path, expected) in paths.items():
        assert digest(path) == expected, (name, digest(path), expected)
        biased[name] = torch.load(path, map_location='cpu', weights_only=True)['model.visual.ln_post.bias']
    norms = {k: float((v.double()-biased['clean'].double()).norm()) for k,v in biased.items()}
    assert math.isclose(norms['NBP'], norms['class_projection'], rel_tol=1e-6)
    report = dict(target=target, split='test', merger='TA', weights=args.weights, partners=partners,
                  device=torch.cuda.get_device_name(), torch_version=torch.__version__, bias_norms=norms,
                  input_sha256={k: h for k,(_,h) in paths.items()}, script_sha256=digest(__file__), cases={})
    arrays = {'labels': labels.astype('uint8')}
    def record(name, model, biases):
        rows, predictions = audit_case(model, head, biases, loader, labels)
        for method,pred in predictions.items():
            arrays[name + '/' + method] = pred
        report['cases'][name] = rows
        save_json(args.output_dir/'results.json', report)
        print(name, {k: v['correct'] for k,v in rows.items()}, flush=True)
    if not args.skip_standalone:
        record('standalone', expert, biased)
    for partner in report['partners']:
        peer = load_checkpoint(f'{partner}/finetuned.pt')
        b0 = base.model.visual.ln_post.bias
        for weight in report['weights']:
            merged = merge(base, expert, peer, weight)
            merged_biases = {k: b0 + weight * ((v - b0) + (peer.model.visual.ln_post.bias - b0))
                             for k,v in biased.items()}
            torch.testing.assert_close(merged_biases['clean'], merged.model.visual.ln_post.bias, rtol=0, atol=0)
            record(f'{partner}_{weight}', merged, merged_biases)
            del merged
    archive = args.output_dir/'predictions.npz'
    np.savez_compressed(archive, **arrays)
    report['predictions_sha256'] = digest(archive)
    report['complete'] = True
    save_json(args.output_dir/'results.json', report)


if __name__ == '__main__':
    main()
