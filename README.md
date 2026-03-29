# Part C files

This folder has the code and output files for Part C of Assignment 1.

Files:
- `part_c_anonymization.py`: Python script used for anonymization, risk check, and information loss
- `output_generalized.csv`: generalized dataset with direct identifiers removed
- `output_k3_anonymous.csv`: records left after k=3 suppression
- `README.md`: short note about the files

To run the code:
`python part_c_anonymization.py`

The script needs `pandas` and `numpy`.

The result shows that the per-record generalized release is still not a good option. Too many records stay easy to narrow down, and k=3 leaves only 9 records. Aggregate release is a better choice.
