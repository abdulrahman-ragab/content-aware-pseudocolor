Source: NIH Chest X-rays dataset, Data_Entry_2017.csv and BBox_List_2017.csv.
Selection: Earliest non-bounding-box image available per patient.
Images selected: 30079
Patients omitted because all their images are in the bounding-box cohort: 726
Cohorts are disjoint by Image Index. Patient identifiers are retained in the metadata for grouping and must not be used to re-identify individuals. Patients can occur in both cohorts; split by Patient ID across both folders to prevent leakage.
One-per-patient selection: exclude every bounding-box image, then select lowest integer Follow-up #, breaking ties by Image Index.
