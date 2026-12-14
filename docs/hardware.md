# Hardware

What we train on, what each card can do, and what we measured. Use it to
decide where a run goes. Training is fp32 on all three cards: they are Pascal
(compute 6.1), where fp16 runs at a small fraction of the fp32 rate, and our
net is too small for tensor cores that these chips do not have anyway.

Numbers marked **measured** came from `nvidia-smi` or from running our code on
that card (dated 2026-12-11). Numbers marked *spec* are from the vendor spec
sheets or derived from them (cores x 2 x clock); they were not measured and
may be off for the exact board.

## The three cards

| | GTX 1050 Ti | Quadro P620 | P104-100 |
|---|---|---|---|
| Role | dev box, lane A | garage, lane B | z0, lane C |
| Chip | GP107 | GP107 | GP104 |
| Compute capability | 6.1 (measured) | 6.1 (measured) | 6.1 (measured) |
| SMs / CUDA cores | 6 / 768 (*spec*) | 4 / 512 (*spec*) | 15 / 1920 (**measured**, torch) |
| Memory | 4096 MiB (**measured**) | 2048 MiB (**measured**) | 8192 MiB, 8109 usable (**measured**) |
| Memory type, bus | GDDR5, 128-bit (*spec*) | GDDR5, 128-bit (*spec*) | GDDR5X, 256-bit (*spec*) |
| Memory clock (max) | 3504 MHz (**measured**) | 2505 MHz (**measured**) | 5005 MHz (**measured**) |
| Memory bandwidth | ~112 GB/s (derived) | ~80 GB/s (derived) | ~320 GB/s (derived) |
| SM clock, max | 1974 MHz (**measured**) | 1354 MHz (**measured**) | 1911 MHz (**measured**) |
| fp32 peak, at spec boost | ~2.1 TFLOPS (*spec*) | ~1.4 TFLOPS (*spec*) | ~6.7 TFLOPS (*spec*) |
| fp32 peak, at measured max clock | ~3.0 TFLOPS (derived) | ~1.4 TFLOPS (derived) | ~7.3 TFLOPS (derived) |
| fp32 matmul 2048x2048 | not measured | not measured | 3.99 TFLOPS (**measured**) |
| Power limit | 75 W (**measured**) | n/a, ~40 W (*spec*) | 180 W, max 217 W (**measured**) |
| PCIe, max | gen 2 x16 (**measured**; this platform) | gen 3 x16 (**measured**) | gen 1 x4 (**measured**) |
| Display | drives the desktop | headless | headless, "3D controller" |
| Free for training | ~1.1 GB (the desktop uses ~2.9 GB) | ~2 GB | ~8 GB |

Driver is 580.178.04 on every machine (the 580xx branch, kept for these old
cards); torch is 2.14.1+cu126. That wheel ships an `sm_60` cubin and no
`sm_61`; it runs on all three cards.

The matmul figure is well under the P104's peak: a 2048 matmul is small, and
the board runs under a 180 W cap. Treat the peaks as ceilings.

## Our training throughput

Stand-in net with our shapes, 320x320 input, one training step (forward,
backward, AdamW), random data so the loader is out of the picture:

| batch | GTX 1050 Ti | Quadro P620 | P104-100 |
|---|---|---|---|
| 8 | ~187 img/s | 130 img/s | 225 img/s |
| 16 | ~184 img/s | 141 img/s | 324 img/s |
| 32 | ~194 img/s | 149 img/s | 537 img/s |
| peak memory at batch 16 | ~0.8 GB | 548 MiB | 548 MiB |

The 1050 Ti and P620 are already saturated at batch 8, so a bigger batch buys
nothing. The P104 is launch-bound at small batches and keeps gaining up to 32:
use batch 32 there.

End to end (real frames, real loader, `dmnn.train`):

| card | batch | workers | img/s | what limits it |
|---|---|---|---|---|
| GTX 1050 Ti | 16 | 8 | ~190 | the GPU |
| Quadro P620 | 16 | 3 | 138 | the GPU (141 alone) |
| P104-100 | 32 | 12 | 274 | the loader (GPU at ~22% utilisation) |
| P104-100, two jobs at once | 32 each | 10 each | 188 + 186 = 374 | the loader; interleaving fills GPU gaps |

P104 batch size, GPU alone (random data): 32 -> 544 img/s, 48 -> 572, 64 -> 588,
96 -> 605, 128 -> 610, 192 -> 618 (6.5 GB), 256 runs out of memory. Past 32 the
gain is under 12%, and with real data z0 is loader-bound, so batch 32 it is.
z0's loader delivers ~20 img/s per worker (2.6 GHz Ivy Bridge, hyperthreads),
against ~57 on garage's idle i5.

Rough speed against the 1050 Ti: P620 about 0.75x; P104 about 1.8x at batch 16
and about 2.8x at batch 32 (GPU alone). A run of 12,000 steps takes about 17
minutes on the 1050 Ti and 23 on the P620.

## Hosts

| host | CPU | threads | RAM | GPU | notes |
|---|---|---|---|---|---|
| dev box | Xeon E5-1650 | 12 | 125 GB | GTX 1050 Ti | runs the desktop; `/mnt/backup` holds data, venv and runs |
| garage | Core i5-3470 | 4 | 31 GB | Quadro P620 | 305 GB free on `/`; `/tmp` is a 16 GB tmpfs |
| z0 | 2x Xeon E5-2650 v2 | 32 | 62 GB (RDIMM) | P104-100 | root disk 99% full: venv and data live on the 32 GB tmpfs `/tmp` and vanish on reboot |
| z2 | 2x Xeon E5-2690 v2 | 40 | 94 GB (UDIMM) | none | CPU training (52 img/s) and frame generation; 48 GB tmpfs |

The data loader costs about 17 ms per sample per core when the machine is idle,
so 190 img/s needs about 4 cores and 540 img/s needs about 10. Garage's four
cores are enough for its P620; z0's 32 threads are plenty for the P104.

## Things that bit us

- **P104-100 needs its power cable.** With the 8-pin disconnected the card
  enumerates on PCIe normally (class "3D controller", BARs mapped, no AER
  errors) but the driver refuses to initialise it: `nvidia-smi` says "No
  devices were found" and the kernel log says `NVRM: GPU ...: GPU does not have
  the necessary power cables connected.` The driver does not fall back to a
  lower power limit. The kernel log needs root; the driver's
  `/proc/driver/nvidia/gpus/*/information` showing `????` for UUID and VBIOS is
  the visible symptom.
- **The P104-100 is not a 1080.** It is a mining part on the GP104 die with 15
  of 20 SMs enabled (1920 cores, the GTX 1070 core count), 8 GB, and a PCIe
  gen 1 x4 link. Our batches are small enough that the link is not a limit.
- **The 1050 Ti drives the desktop**, so about 2.9 GB of its 4 GB is already
  taken and a second job on it can run out of memory. One training job at a
  time (`scripts/overnight.py` enforces this per machine).
- **Venvs are not relocatable**, but `python -m` from a copied venv works when
  the interpreter sits at the same absolute path (see PLAN.md, extra CPU
  machines). `/mnt/backup` must not be mounted `noexec` on the dev box.
