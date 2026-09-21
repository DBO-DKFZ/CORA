# Dermatology reader study

`manifests/` contains the 20 sampled group assignments produced by
`scripts/reader_study/01_sample_questions.py`.

`materials/en/` contains the highlighted English manifests and their rendered
PDF/PNG sources. `materials/de/` contains the German participant materials for
groups 17–20. Both language directories include the URL map consumed by the
corresponding Jotform builder.

German groups use the same local `group_XX` naming convention as English
groups. Their existing hosted PDFs retain `group_XX_de` in the remote URL;
`06_upload_files.py` preserves that mapping on future uploads.

The large manifests and rendered materials are intentionally ignored by Git.
The organization README files and preparation code remain version controlled.
