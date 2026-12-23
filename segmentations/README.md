# Manual lead segmentations

Manual DBS lead segmentations for the 24 public post-op CTs used to test LeadSeg in our paper, *Deep
Learning-based Segmentation of Multitarget Deep Brain Stimulation Lead Trajectories on Postoperative CT*.

| Folder | CTs | Source of the CTs |
|---|---|---|
| `open-DBS/` | 14 | open-DBS dataset: Ren J, Jiang C, Zhang W, et al. Precision imaging of individual human brains during deep brain stimulation (open-DBS). Science Data Bank. 2025. doi:10.57760/sciencedb.26302 |
| `Lead-Tutor/` | 10 | Lead-DBS tutorial data ([lead-dbs.org](https://www.lead-dbs.org)) |

The CTs themselves are not included: download them from the sources above.

## Files

Each subject folder holds two segmentations of the same CT, one from each rater:

- `<subject>_segmentation_ct_ec.nii.gz`: Rater 1
- `<subject>_segmentation_ct_mm.nii.gz`: Rater 2

Each file is a binary mask (1 = lead, 0 = background) on the same voxel grid as the original CT.

## Use

Research use only, not for clinical decisions. If you use these segmentations, please cite our paper and the
source dataset of the CTs.
