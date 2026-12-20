"""Сквозные проверки refinement, масок, split и resume."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from upscaler.data.align import kabsch_superimpose
from upscaler.data.dataset import BucketBatchSampler, ProteinUpscalingDataset, collate_batch
from upscaler.data.preparation import prepare_input, prepare_pair
from upscaler.loss.loss import FAPELoss, ClashLoss, PhysicsLoss, RmsdLoss, LddtLoss
from upscaler.model.geometric import frames_from_bb_coords, rots_from_vec
from upscaler.model.upscaler import ProteinUpscaler
from upscaler.tests import ComponentTestCase
from upscaler.tests.quick_training_experiment import synthetic_dataset
from upscaler.tests.test_data_components import _write_structure
from upscaler.training.pipeline import TrainingPipeline, true_data
from upscaler.training.split import split_indices_by_uniprot
from upscaler.training.train import train_model
from upscaler.utils.metrics import QualityMetrics


def pipeline(device='cpu', amp=False):
    model = ProteinUpscaler().to(device)
    return TrainingPipeline(model, FAPELoss(), torch.optim.AdamW(model.parameters(), lr=1e-4),
                            torch.device(device), use_amp=amp)


class ResearchContracts(ComponentTestCase):
    def test_equivariance_and_batch_independence_after_training(self):
        sample = synthetic_dataset(1, 8, 71)[0]
        single = collate_batch([sample])
        together = collate_batch([synthetic_dataset(1, 14, 43)[0], sample])
        pipe = pipeline()
        for _ in range(2):
            pipe.train_one_batch(single)
        with torch.no_grad():
            model = pipe.model.eval()
            pred = model(single)
            self.assertGreater((pred['coords'] - single['coords_bad']).abs().max(), 1e-3)
            padded = model(together)
            torch.testing.assert_close(padded['coords'][1, :32], pred['coords'][0], rtol=0, atol=1e-4)
            self.assertFalse(padded['coords'][1, 32:].any())
            for q in [torch.eye(3), *rots_from_vec(torch.randn(4, 3))]:
                t = torch.randn(3) * 4
                moved = dict(single, coords_bad=single['coords_bad'] @ q.T + t,
                             trans_bad=single['trans_bad'] @ q.T + t, rots_bad=q @ single['rots_bad'])
                output = model(moved)
                for key in ('coords', 'trans'):
                    torch.testing.assert_close(output[key], pred[key] @ q.T + t, rtol=0, atol=1e-4)
                torch.testing.assert_close(output['rots'], q @ pred['rots'], rtol=0, atol=1e-4)
            broken = single['res_map'].clone()
            broken[0, 0] = -1
            with self.assertRaisesRegex(ValueError, 'res_map'):
                model(dict(single, res_map=broken))

    def test_frames_and_reflection(self):
        origin = torch.zeros(3)
        for n in (origin, torch.ones(3), torch.full((3,), float('nan'))):
            with self.assertRaises(ValueError):
                frames_from_bb_coords(n, origin, torch.ones(3))
            r, t, valid = frames_from_bb_coords(n, origin, torch.ones(3), return_mask=True)
            self.assertFalse(valid)
            self.assertTrue(torch.isfinite(r).all() and torch.isfinite(t).all())
        v = torch.tensor([[1e-4, 0., 0.], [0., 0., 0.]], dtype=torch.float16, requires_grad=True)
        rot = rots_from_vec(v)
        rot.sum().backward()
        self.assertTrue(torch.isfinite(rot).all() and torch.isfinite(v.grad).all())
        x = np.vstack([np.zeros(3), np.eye(3)])
        _, rmsd, rotation, _ = kabsch_superimpose(x, x * [-1, 1, 1])
        self.assertGreater(rmsd, .1)
        self.assertAlmostEqual(np.linalg.det(rotation), 1.)

    def test_input_independent_of_missing_target_residues_and_atoms(self):
        with tempfile.TemporaryDirectory() as directory:
            low, high = (Path(directory) / f'{k}.pdb' for k in ('low', 'high'))
            _write_structure(str(low), 'A', 1, np.zeros(3))
            high.write_text('\n'.join(line for line in low.read_text().splitlines()
                                      if not (line.startswith('ATOM') and
                                              (int(line[22:26]) == 3 or line[12:16].strip() == 'O'))) + '\n')
            inputs = prepare_input(low, chain_id='A')
            pair = prepare_pair(low, high, .8, chain_id='A')
            complete = prepare_pair(low, low, .8, chain_id='A')
            for key, tensor in inputs.items():
                torch.testing.assert_close(pair[key], tensor)
                torch.testing.assert_close(complete[key], tensor)
            self.assertEqual(pair['target_mask'].sum(), 21)
            self.assertEqual(pair['target_res_mask'].sum(), 7)
            self.assertNotIn('coords_good', collate_batch([inputs]))
            batch = collate_batch([pair])
            self.assertEqual(batch['mask'].sum(), 32)
            metrics = QualityMetrics().evaluate(batch['coords_bad'], batch)
            self.assertLess(metrics['rmsd'], 1e-5)
            self.assertEqual(metrics['lddt'], 1.)
            pred = dict(coords=batch['coords_bad'], rots=batch['rots_bad'], trans=batch['trans_bad'],
                        mask=batch['mask'], res_mask=batch['res_mask'])
            loss = FAPELoss(clash_weight=0.)
            batch['trans_good'][~batch['target_res_mask']] = 10000.
            self.assertLess(loss(pred, true_data(batch))[0], .001)

    def test_topology_not_dense_residue_adjacency(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.pdb'
            _write_structure(str(path), 'A', 1, np.zeros(3))
            records = []
            for line in path.read_text().splitlines():
                if line.startswith('ATOM'):
                    i = int(line[22:26])
                    if i == 3:
                        continue
                    if line[12:16].strip() == 'N' and i in (2, 4):
                        # Even a plausible C-N distance cannot bridge a missing residue.
                        line = line[:30] + f'{3.33:8.3f}{0.:8.3f}{1.:8.3f}' + line[54:]
                    if i == 2 and line[12:16].strip() == 'C':
                        line = line[:30] + f'{4.66:8.3f}{0.:8.3f}{1.:8.3f}' + line[54:]
                records.append(line)
            path.write_text('\n'.join(records) + '\n')
            sample = prepare_input(path)
            self.assertEqual(sample['peptide_bond_index'].tolist(), [[2, 4]])
            b = collate_batch([sample])
            coords = b['coords_bad'].clone()
            coords[0, 4, 0] += 2
            physics = PhysicsLoss()(coords, b['atom_types'], peptide_bond_index=b['peptide_bond_index'])
            self.assertGreater(physics, 1.)

    def test_clash_exact_collision_bond_masks_and_padding(self):
        xyz = torch.zeros(1, 3, 3)
        ids = torch.tensor([[1, 2, 1]])
        kwargs = dict(mask=torch.tensor([[True, True, False]]), res_map=torch.tensor([[0, 1, -1]]))
        for fn in (ClashLoss(), QualityMetrics().compute_clash_score):
            self.assertGreater(fn(xyz, ids, **kwargs), 0.)
            normal = xyz.clone()
            normal[0, 1, 0] = 1.33
            self.assertEqual(fn(normal, ids, **kwargs, peptide_bond_index=torch.tensor([[[0, 1], [-1, -1]]])), 0.)

    def test_loss_masks_and_per_structure_normalization(self):
        b = collate_batch([synthetic_dataset(1, r, r)[0] for r in (4, 9)])
        fn = FAPELoss().compute_fape
        def fape(idx):
            return fn((b['rots_bad'][idx], b['trans_bad'][idx]),
                      (b['rots_good'][idx], b['trans_good'][idx]), b['res_mask'][idx])
        torch.testing.assert_close(fape(slice(None)), (fape(slice(1)) + fape(slice(1, 2))) / 2)
        target = torch.tensor([[[0., 0., 0.], [2., 0., 0.], [0., 0., 0.]]])
        pred = torch.tensor([[[0., 0., 0.], [2.5, 0., 0.], [100., 0., 0.]]], requires_grad=True)
        mask = torch.tensor([[True, True, False]])
        self.assertAlmostEqual(RmsdLoss()(pred, target, mask).item(), .5 / 2**.5)
        LddtLoss()(pred, target, mask=mask).backward()
        self.assertGreater(pred.grad.abs().sum(), 0.)
        self.assertFalse(pred.grad[0, 2].any())
        self.assertAlmostEqual(float(QualityMetrics.compute_rmsd(pred[:, :2], target[:, :2])), .25)

    def test_weighted_physics_loss_has_signal_and_skips_empty_edges(self):
        sample = synthetic_dataset(1, 4, 7)[0]
        batch = collate_batch([sample])
        pred = {
            'coords': batch['coords_bad'].clone(),
            'rots': batch['rots_bad'], 'trans': batch['trans_bad'],
            'mask': batch['mask'], 'res_mask': batch['res_mask'],
        }
        pred['coords'][0, 4, 0] += 0.1
        pred['coords'].requires_grad_(True)
        target = true_data(batch)
        target['peptide_bond_index'] = batch['peptide_bond_index']
        loss, metrics = FAPELoss(clash_weight=0., physics_weight=1.,
                                 physics_tolerance=.03)(pred, target)
        self.assertGreater(float(metrics['physics']), 0.)
        loss.backward()
        self.assertTrue(torch.isfinite(pred['coords'].grad).all())
        self.assertGreater(float(pred['coords'].grad.abs().sum()), 0.)
        target = batch['coords_good'].clone()
        target[:, 4, 0] += 0.25
        reference_loss, _ = FAPELoss(clash_weight=0., physics_weight=1.,
                                     physics_tolerance=.03)(
            {'coords': batch['coords_bad'], 'rots': batch['rots_bad'],
             'trans': batch['trans_bad'], 'mask': batch['mask'],
             'res_mask': batch['res_mask']},
            {**true_data(batch), 'coords': target,
             'target_mask': batch['mask'],
             'peptide_bond_index': batch['peptide_bond_index']},
        )
        self.assertGreater(float(reference_loss), 0.)
        empty = torch.full((1, 0, 2), -1, dtype=torch.long)
        self.assertEqual(float(PhysicsLoss()(batch['coords_bad'], batch['atom_types'],
                                             peptide_bond_index=empty)), 0.)

    def test_full_training_resume_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            for uid in ('A', 'B', 'C'):
                for resolution in (1.5, 4.1):
                    name = uid + str(int(resolution))
                    path = root / (name + '.pdb')
                    _write_structure(str(path), 'A', 1, np.zeros(3))
                    if resolution > 3:
                        text = path.read_text().replace('   1.000   1.000   0.000', '   1.200   1.000   0.000')
                        path.write_text(text)
                    records.append(dict(uniprot_id=uid, pdb=name, resolution=resolution))
            csv = root / 'data.csv'
            pd.DataFrame(records).to_csv(csv, index=False)
            args = dict(csv_file=csv, data_folder=root, prefilter_cache=root/'cache',
                        num_workers=0, device=torch.device('cpu'), batch_size=1)
            train_model(**args, checkpoint_dir=root/'full', num_epochs=2)
            resumed = root/'resumed'
            train_model(**args, checkpoint_dir=resumed, num_epochs=1)
            train_model(**args, checkpoint_dir=resumed, num_epochs=2, resume_from_checkpoint=resumed/'last.pt')
            self.assertTrue((resumed/'best.pt').exists() and (resumed/'baseline.json').exists())
            manifest = json.loads((resumed/'experiment.json').read_text())['manifest']
            self.assertEqual(len(manifest), 3)
            expected = torch.load(root/'full'/'last.pt', map_location='cpu')
            actual = torch.load(resumed/'last.pt', map_location='cpu')
            self.assertEqual(actual['pipeline_state']['global_step'], 4)
            torch.testing.assert_close(actual['model_state_dict'], expected['model_state_dict'], atol=0, rtol=0)

    def test_budgets_and_filter_independent_splits(self):
        class Lengths:
            split_uids = ['A', 'B', 'C', 'D', 'E', 'F']
            def __len__(self):
                return len(self.lengths)
            def uniprot_id_for_pair(self, i):
                return self.split_uids[i]
            def get_num_residues(self, i):
                return self.lengths[i]
            get_num_atoms = get_num_residues
        dataset = Lengths()
        dataset.lengths = [2, 2, 3, 4, 4, 4]
        sampler = BucketBatchSampler(dataset, 4, pair_budget=18, seed=3)
        self.assertEqual(list(sampler), list(sampler))
        for batch in sampler:
            self.assertLessEqual(len(batch) * max(map(dataset.get_num_residues, batch))**2, 18)
        before = split_indices_by_uniprot(dataset)
        dataset.lengths.pop()
        self.assertEqual(tuple([i for i in part if i < 5] for part in before), split_indices_by_uniprot(dataset))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA device required')
    def test_cuda_amp(self):
        pipe = pipeline('cuda', True)
        b = collate_batch([synthetic_dataset(1, r, 42)[0] for r in (6, 10)])
        for _ in range(2):
            loss, metrics = pipe.train_one_batch(b)
            self.assertTrue(torch.isfinite(loss) and torch.isfinite(metrics['grad_norm']))
        self.assertGreater(pipe.validate([b])['val_lddt'], 0.)
