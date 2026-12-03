# Force-plate data

Three static cutting-posture trials from a BMEG 330 lab session, recorded with the participant's consent:
`normal_cut.txt`, `upright_cut.txt` and `low_cut.txt`.

Each row is one sample from an AMTI BP400600 force plate at 1000 Hz, with six comma-separated channels:
Fx, Fy, Fz (N) and Mx, My, Mz (N·m), with Fz vertical. Order, units and rate were confirmed from the
plate's original `.bsf` recordings, which hold the same samples in lb and in-lb.
Trailing all-zero rows are padding and are removed when loading.

The original `lowCut.txt` contained the same 30,000-sample trial repeated four times. Only the first copy is kept here.
