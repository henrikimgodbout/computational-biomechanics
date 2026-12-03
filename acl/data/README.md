# Force-plate data

Three static cutting-posture trials from a BMEG 330 lab session, recorded with the participant's consent:
`normal_cut.txt`, `upright_cut.txt` and `low_cut.txt`.

Each row is one sample with six comma-separated channels, read here as
Fx, Fy, Fz (N) and Mx, My, Mz (N·m), with Fz vertical. The order and units are inferred from the data
and still need confirming against the lab's force-plate documentation. The sampling rate is not recorded in the files.
Trailing all-zero rows are padding and are removed when loading.

The original `lowCut.txt` contained the same 30,000-sample trial repeated four times. Only the first copy is kept here.
