# measured from two completed production runs (see report)
GPU_S_PER_STRUCT = 62.6          # mean of 62.3 (immrep22_immrep23) and 63.0 (immrep25)
STRUCT_PER_GPU_HR = 3600/GPU_S_PER_STRUCT
BATCH = 20
PARALLEL = 4
JOB_WALL_MEDIAN_S = 1228         # median observed, request 02:00:00

def report(n_tcr, n_epi, label):
    n = n_tcr*n_epi
    gpuh = n*GPU_S_PER_STRUCT/3600
    jobs = -(-n//BATCH)
    print(f"{label}: {n_tcr} TCRs x {n_epi} epitopes = {n:,} structures")
    print(f"   {jobs:,} batch jobs of {BATCH}  |  {gpuh:,.1f} GPU-hours")
    for conc in (1, 10, 50, 200):
        wall_h = jobs*JOB_WALL_MEDIAN_S/3600/conc
        print(f"   {conc:>3} concurrent GPUs -> {wall_h:,.1f} h wall ({wall_h/24:,.1f} d)")
    print()

print(f"measured: {GPU_S_PER_STRUCT:.1f} GPU-s/structure = {STRUCT_PER_GPU_HR:.1f} structures/GPU-hour (A100-80GB, {PARALLEL}-way shared)\n")
report(100, 2, "(a)")
report(1000, 2, "(b)")
report(713653, 2, "(c) full COVID clonotype set")
# serial / unbatched comparison
print("unbatched (1 structure per GPU job, -t 00:08:00): 159 GPU-s/structure measured")
for n_tcr,lab in ((100,'a'),(1000,'b'),(713653,'c')):
    print(f"  ({lab}) {n_tcr*2:,} structures -> {n_tcr*2*159/3600:,.1f} GPU-hours, {n_tcr*2:,} separate slurm jobs")
# disk
print()
PDB=262000; PAE=672000; PLDDT=3400; OTHER=3000
per = (PDB+PAE+PLDDT+OTHER)
print(f"disk per structure ~{per/1e6:.2f} MB (pdb+PAE npy+plddt+tsv)")
for n_tcr,lab in ((100,'a'),(1000,'b'),(713653,'c')):
    print(f"  ({lab}) {n_tcr*2*per/1e12:.3f} TB" if n_tcr>10000 else f"  ({lab}) {n_tcr*2*per/1e9:.2f} GB")
