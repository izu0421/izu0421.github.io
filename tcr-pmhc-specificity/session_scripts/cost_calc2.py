G=62.6; B=20; W=1228; MB=3
for n,lab in ((100,'a'),(1000,'b'),(713653,'c')):
    s=n*2; gh=s*G/3600; jobs=-(-s//B)
    print(f"({lab}) {n:,} TCR x2 = {s:,} struct | {jobs:,} jobs x20 | {gh:,.1f} GPU-h | disk {s*MB/1024:,.1f} GiB ({s*MB/1024/1024:,.2f} TiB)")
    print(f"      wall: 20 GPUs {jobs*W/3600/20:,.1f} h | 296 GPUs (whole ampere partition) {jobs*W/3600/296:,.1f} h")
print()
print("already spent on existing runs:")
print(f"  immrep22_immrep23  4,103 struct  71.1 GPU-h (measured)")
print(f"  immrep25_neg       8,000 struct 140.1 GPU-h (measured)")
print(f"  SARS_CoV_2_0_2375  2,327 struct {2327*159/3600:.1f} GPU-h (unbatched, measured)")
tot=71.06+140.06+2327*159/3600
print(f"  subtotal ~{tot:.0f} GPU-h for 14,430 structures")
print(f"  full COVID set is {24819/tot:.0f}x that entire history")
print(f"  (c) at 296 GPUs continuous = {24819/296/24:.1f} days; one A100 = {24819/24/365:.1f} years")
