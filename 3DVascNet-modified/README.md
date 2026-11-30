# 3D Vasculature Quantification

The `quantification.py` script contains a modified version of the 3D vascular quantification pipeline from [3DVascNet](https://github.com/HemaxiN/3DVascNet) (Narotamo et al., 2024). Modifications include Gaussian smoothing of segmentation masks, pruning of short skeleton branches, removal of disconnected skeleton fragments, and additional branch-level measurements.

Specify your `masks_dir` and `resolution_file` paths in the script and structure the input directory as follows:

```text
root_dir/
├── resolution.xlsx              # Excel file with voxel resolution for each image
├── vasculature_masks/           # Input cleaned segmentation masks
│   ├── group1_img01_segmentation.tif
│   ├── group1_img02_segmentation.tif
│   └── group2_img01_segmentation.tif
└── quantification.py            # Modified 3DVascNet quantification script
```

For `resolution.xlsx`, specify each image's X, Y, and Z voxel dimensions in µm/pixel. The `Image` column must match the corresponding segmentation mask filename:

```text
┌────────────────────────────────┬──────┬──────┬──────┐
│ Image                          │ resz │ resy │ resx │
├────────────────────────────────┼──────┼──────┼──────┤
│ group1_img01_segmentation.tif  │ 0.8  │ 0.2  │ 0.2  │
│ group1_img02_segmentation.tif  │ 0.8  │ 0.2  │ 0.2  │
│ group2_img01_segmentation.tif  │ 1.0  │ 0.5  │ 0.5  │
└────────────────────────────────┴──────┴──────┴──────┘
```

The script calculates vascular density, avascular volume percentage, branching point density, mean branch length, and mean vessel radius. Results are saved to `features3d.csv`, with additional branch-level measurements exported as individual CSV files. Create the branch-record output directory specified in the script before running it.

### Attribution and License

This script was adapted from [3DVascNet](https://github.com/HemaxiN/3DVascNet), developed by Narotamo et al. (2024), and modified for use in our vascular analysis workflow.

The modified code is redistributed under the GNU General Public License v3.0 (GPL-3.0). See the accompanying [LICENSE](LICENSE) file for details.

Original project resources:

- [3DVascNet GitHub repository](https://github.com/HemaxiN/3DVascNet)
- [3DVascNet Hugging Face](https://huggingface.co/Hemaxi)
- [Original publication](https://doi.org/10.1161/ATVBAHA.124.320672)

### Citation

```bibtex
@article{narotamo20243dvascnet,
  title={3DVascNet: An Automated Software for Segmentation and Quantification of Mouse Vascular Networks in 3D},
  author={Narotamo, Hemaxi and Silveira, Margarida and Franco, Cl{\'a}udio A},
  journal={Arteriosclerosis, Thrombosis, and Vascular Biology},
  year={2024},
  publisher={Am Heart Assoc}
}
```
