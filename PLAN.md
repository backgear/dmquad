# Plan

Goal: a Data Matrix-only locator. Input 320x320 RGB, CPU TFLite inference,
small enough (target < 1 MB int8, a few ms per frame). For each code it
returns what the next stage (dmrs) needs as a starting estimate:

- centre (x, y) in pixels
- scale: module size or side length in pixels
- orientation: rotation of the code, any angle (a square repeats every 90
  degrees, so the model predicts it modulo 90; the later stage's finder
  pattern settles which quarter)
- skew/shear (stretch goal; see "Output")
- score

The target use: flat labels, close range, ~60 degree wide-angle lens, so
perspective skew and barrel distortion are normal, and codes are partly
hidden (bags, parts), shadowed, or washed out by glare. Many codes per frame.
Other symbologies (QR, Code128, ...) must NOT fire.

## Output: corners, not boxes

An axis-aligned box cannot express orientation or skew, and a rotated code's
box is loose. The model predicts the code's four corners instead. Centre,
scale, orientation and shear all follow from the corners with plain geometry
outside the network. Ordering is ambiguous for a symmetric square, so corner
labels use the code's own finder pattern (solid L edge) to fix the order, and
the loss is taken modulo the 4 rotations (min over cyclic shifts) so the net
need not guess the L when it is hidden.

Cost: more output channels (8 offsets) and harder training than a box.
Fallback if corners will not converge: centre + log scale + (sin 4θ, cos 4θ)
orientation, which loses skew.

## Data: the public set is not enough

mapo80/barcodes gives backgrounds, other-symbology distractors, and 8,692
DataMatrix positives with 4-point polygons (measured; see below). So it does
carry corner/orientation labels, mildly: mostly upright, no real perspective
or lens distortion. But the positives are all synthetic, mostly large
multi-region symbols with ~2 px modules, nothing like small coarse codes
under glare, occlusion and tight margins. So:

1. Synthetic generator (primary source of positives). Encode random ECC200
   symbols (sizes 10x10 to 26x26 at least, matching dmrs; also rectangular
   is out of scope), render at random module size and print quality, then
   composite onto backgrounds with a known homography. Every corner is
   exact by construction. Degradations, all applied after placement:
   - perspective: homography with up to ~60 degree viewing angle
   - rotation: uniform 0-360, flips excluded (mirrored codes are not valid)
   - radial lens distortion (barrel, k1/k2 sampled), applied to the whole
     frame, corners remapped through the same warp
   - occlusion: random opaque/translucent blobs, plastic-bag-like low
     contrast overlays, other objects pasted from the background pool
   - illumination: soft shadows, linear gradients, saturated glare patches,
     colour cast, label stock tints (white, yellow, blue tape over code)
   - blur, JPEG, sensor noise, 320 resize
   Several codes per frame, including rows of near-identical labels like the
   bins photos.
   - quiet zone: the spec asks for 1 module of clear space, real labels
     do not give it. Each side's margin is sampled independently, from a
     full module or more down to zero, and sometimes negative (a neighbour
     overlaps the code's outer modules). Roughly a third of codes get at
     least one side at zero margin, and some get two or three.
   - what abuts the code: text, another code, a label edge, a bin wall, a
     part, tape. Its colour is sampled independently of the code: light
     (blends with the quiet zone), mid-grey, saturated, or as dark as the
     code's own modules. The dark case is the hardest: a black neighbour
     touching the solid L edge hides where the code ends. Corner labels
     stay where the code is, so the model has to learn the module grid and
     not "dark blob on pale background".
   The risk this guards against: the model learns "a dark square with a
   white halo" and then misses codes in tight bins or on cluttered labels.
   Eval check: the jittered crops include codes near label edges; add
   synthetic eval frames with the margin forced to zero on 1, 2, 3 sides
   and report recall by margin.
2. Backgrounds and distractors from the public set with every DataMatrix
   region inpainted or avoided; images with other symbologies stay in as
   hard negatives with no positive label. This is where "don't get distracted
   by QR" is trained.
3. Public DM positives: use with their polygons as corner labels, at lower
   weight and with size class recorded (all are synthetic; none are real).
4. The user's own photos (see below) are an eval set, not training data.

## What is in the public set (measured)

From the COCO annotations and the images (scripts/dm_sizes.py,
dmnn/dmsize.py; per-code results in data/dm_sizes.json):

- 30,727 images on disk. coco_annotations.json lists 35,656 because 4,929
  files (part01, part06) appear twice with identical annotations. Unique
  DataMatrix annotations: **8,692**, not the 9,944 on the HF card.
- Every DataMatrix has a 4-point polygon, so corner labels exist for the
  public data; all are square (aspect 1.0, no rectangular symbols). About
  79% are within 10 degrees of axis-aligned, the rest spread evenly.
- All DataMatrix positives are synthetic (parts 01-09). The 720 real01
  images carry no annotations at all, so they have no labels, and cannot be
  used as negatives either since they may contain unlabeled codes.
- train/val/test JSONs list 31,420 unique files against 30,727 on disk, so
  they overlap. Do not trust the shipped split; step 3 rebuilds it.

### Symbol size

Module count is not annotated. Estimated from the images:

| class | codes | share |
|---|---|---|
| multi-region, 32x32 and up (alignment cross visible) | 5,574 | 64% |
| single-region 10-26, size resolved | 1,441 | 17% |
| single-region 10-26, size unresolved | 1,677 | 19% |

Resolved single-region sizes: 10x10 99, 12x12 61, 14x14 34, 16x16 203,
18x18 26, 20x20 57, 22x22 443, 24x24 209, 26x26 309.

What this means for the target (10x10 and near):

- The public set is dominated by large symbols with tiny modules: typically
  about 2.3 px per module at 512, about 1.5 px at 320. They look like
  texture. 10x10 is about 1% of the codes. Your labels at 5+ px per module
  are a different regime, so the public positives teach little about them.
- The synthetic generator therefore owns the size distribution: weight it
  to 10x10 through 26x26 (what dmrs supports), 10x10 heavy.
- DECIDED: multi-region symbols (32x32 and up) are distractors, not
  positives. The model must not fire on them, same as QR. Consequences:
  the 5,574 multi-region codes in the dataset become hard negatives (a
  code present, no label), which is the opposite of how the dataset labels
  them; the generator also renders multi-region codes as distractors; eval
  reports false positives on them separately. Public-set positives drop to
  the 3,118 single-region codes. The ~100 codes with cross depth 0.3-0.5
  are ambiguous: mask them out of the loss (ignore) rather than label
  them either way. The boundary is hard for the model: 26x26 is a
  positive, 32x32 a negative, and at small module sizes they differ mainly
  by the alignment cross.
- The generator records the true module count for every code it makes. Size
  is a tracked attribute throughout: train/val summaries report counts by
  size, and eval reports recall by size and by pixels per module.

Estimator, and how far to trust it: it finds the grid pitch that module
edges line up with. On rendered codes it was right on 16 of 16 at 6+ px
per module and 13 of 16 at 4 px (the rest abstained, none wrong); sizes
10, 14, 16, 18, 20, 22, 24, 32 tested. Not validated at the 2.3 px per
module where most of this data sits, and it abstains on 54% of the
single-region codes, so the resolved counts are a biased subset (it
resolves the larger, sharper codes). The multi-region cross detector
separated rendered 32/48/52 from 10-24 cleanly (depth >= 0.73 vs <= 0.22),
including at 2 px per module, and the real data's depth histogram is
bimodal with a valley at the 0.35 threshold.

## Generator status (dmnn/synth.py)

Written and checked; no degradations are tuned yet. What is verified:

- Label geometry is exact. In clean mode (no occlusion, lighting, blur,
  lens) an independent estimator recovers the true module count for 98.4%
  of 123 visible codes, with zero confident-but-wrong; the solid L is on the
  labelled left+bottom for 97-98%. (scripts/check_synth.py)
- The lens model round-trips to ~1e-12 in both directions, including points
  three frames outside the view. It was broken twice on the way: the
  polynomial folded back inside the frame, and a fixed-point inverse
  diverged. Fixed by bounding k1/k2, continuing the map linearly past
  rho 1.5, and inverting per radius with Newton.
- The encoder returns exactly the requested size (content length alone does
  not fix it; each draw is verified).
- Known gaps: the 2-3% of order/size misses are unexplained and unexamined;
  occlusion coverage and the 'visible' number have no independent check;
  QR labels are untested. Speed was ~0.35 s/frame/process; after moving
  masks, shading, noise and the inverse-warp maps to lower resolution (maps:
  inverted every 4 px and interpolated; in-plane error median 0.0001
  modules, p99.9 0.008, worst 0.08 = ~0.2 px at 320, at extreme
  perspective) it is ~1.6-1.8x faster: z2 49.5 frames/s on 20 procs, z0
  21.7 on 8, this machine 16.6 on 6 (~88/s together, 100k frames in ~20
  min). The geometry check was re-run after the change (size 100%, L order
  98.3% over 121 codes). Still far below the ~190 img/s the GPU can
  consume, which is why frames are cached (next section).
  Low-resolution masks need a minimum blur (~0.8 low-res px): without it a
  hard-edged occluder shows 4-pixel stair steps no camera produces (seen,
  fixed). The pilot frames in synth/pilot predate that fix (version
  synth-7de30a835a) and are throwaway.

## Caching and publishing the generated frames

Status: dmnn/gen.py is written and piloted (1,200 frames: 400 on z0, 800 on
z2, rsynced back; every record carries the same generator version; frames
from the remote hosts are bit-identical to local renders of the same seeds,
so seed ranges can be split across machines). Usage:
`python -m dmnn.gen OUT --start S --count N [--procs P] [--bg-index IDX
--images DIR]`; resumable; procedural backgrounds unless --bg-index is
given. Measured ~133 KB per frame (PNG level 3), so 100k frames ~13 GB. The
generator version is a hash of synth.py, so any edit changes it. NOT done:
the full run; degradation tuning should be settled first.

Decision: generate offline, cache to disk, train from the cache. Online
generation cannot keep the GPU fed (above), and a fixed set can be versioned,
audited and published.

- Store lossless (PNG) frames WITHOUT sensor noise and WITHOUT JPEG, plus a
  labels.jsonl: corners, class, size n, visible/covered/outside, margins,
  px per module, tilt, theta, seed, generator version, background source.
  Optics (blur) is baked in; noise, JPEG and gamma are applied at load time,
  randomly per epoch, so one cached frame yields many training samples and
  no artefact is baked in. Rough size: 60-150 KB per frame; 100k frames
  ~10 GB on the backup disk.
- Rotation 90/180/270 may be used as load-time augmentation (relabel the
  corners cyclically); flips may not (a mirrored code is not valid).
- Publishing: the frames are ours except the backgrounds. Procedural
  backgrounds are fully ours. Photo backgrounds come from mapo80/barcodes,
  whose licence chain is unverified (see Licensing). So the publishable
  release uses procedural backgrounds only (or backgrounds with a clean
  licence); a photo-background variant stays private for training unless the
  chain is cleared. bg_source is recorded per frame to make that split
  mechanical. Also needed before release: a licence chosen by the user, the
  generator committed so "generator version" means something (the repo has
  no commits yet), and a dataset card.

## Compression (PNG vs JPEG)

Measured, with the limits stated: on clean frames at 3-7 px per module,
JPEG at q30 to q95 (4:2:0 chroma) did not raise the module bit-error rate
(~3-5%, set by the blur and ink spread we add; 42 codes after filtering for
clear margins, so this is a weak test, and an earlier grid-pitch estimator
test was insensitive to JPEG by construction). Conclusions:

- Cache lossless; apply JPEG at load. Baking in one JPEG quality removes the
  option, and published training data is better lossless.
- Model the pipeline order. A real camera frame is JPEG'd at native
  resolution, then downscaled, which averages the 8x8 blocks away; JPEG
  applied after the downscale to 320 (the current finish()) is the worst case.
  Do both: JPEG at the 2x stage before downsampling (camera-like, most
  samples), JPEG at 320 (some), none (some, since the deployed TFLite input
  may be raw camera/YUV frames, not JPEG).
- Risk to watch: below ~2 px per module the artefacts matter more (blocks
  are the size of modules); the public-set codes (~1.5 px) are there.
- Done: finish() is split into optics() (blur + downsample, baked into the
  cache) and degrade() (gamma, noise, JPEG, applied at load time with its
  own rng). Consequence: the cache holds 320x320 frames, so the camera-like
  "JPEG at 2x then downsample" option is not available from the cache; JPEG
  at 320 (the worst case) or none is. Revisit only if eval shows the model
  is sensitive to JPEG; the bit-error test says it is not at >= 3 px per
  module.

## Occlusion policy

A code is only worth finding if the later stage can decode it, and that
needs about half of it visible. Define covered fraction = the share of the
code's area hidden by an occluder or outside the frame/crop. Then:

- covered <= 50%: positive. The model should find it, with corners placed
  where the whole code would be.
- covered > 50%: ignore. A certain decode miss, so neither a target nor a
  false positive: the heatmap loss is masked in a window around such a
  code, so the net is not punished for firing or for staying quiet.
- 40-60% is a grey band where the label is a guess; the ignore threshold
  is a parameter, not a fact.

One definition serves both the crop rule below (visible = inside the crop)
and occlusion (visible = not covered). They multiply: a code half out of the
crop and half covered is 25% visible, so ignored.

Why ignore, not negative: training the model to stay silent on a 60%
covered code teaches it to distrust the 45% covered ones next door, which
is the opposite of what is wanted.

In the generator, occluders are known shapes placed after the code, so the
covered fraction is computed exactly from the corner polygon and the
occluder masks, any angle, any number (opaque blobs, translucent bag-like
overlays, other objects from the background pool). Translucent covers
count as covered only if they hide the modules; a faint haze does not.

Eval reports recall by covered-fraction bin (0-10, 10-25, 25-40, 40-50,
and for information 50-60, 60+), plus capture-range accuracy for the hits,
since a code 45% covered may be found but with its corners off.
For the real photos the covered fraction is hand-estimated per code
(the "F" label is about 5%, counting the quiet zone) and recorded alongside the corner
labels.

## Eval

Hold-out set, never trained on:

- /tmp/IMG_20261205_130435950_HDR.jpg, /tmp/IMG_20261205_132329977.jpg:
  bins photos, 10 to 13 labelled codes A-M, upright, 4080x3072 (downscaled
  and tiled/cropped to 320x320 frames; see resolution note).
- /tmp/IMG_20261207_093704932.jpg: close-up, several codes, tape over some
  of them, a linear barcode that must not fire.
- ~/dmrs/docs/_static/label-f.png (610x225) and
  ~/dmrs/tests/fixtures/images/bins-f.png (240x240): the "F" label. About
  5% covered if the quiet zone counts, and no bad modules if the grid is
  placed well. So it is not an occlusion case: it is hard for localisation
  (a part abutting the code, tilt, glare, tight margin) and the target is a
  corner estimate good enough that the grid lands right.
- The "D" code in the large bins photo, which is parameter-sensitive in the
  current locator. Track it individually: does the model find it, and is the
  estimate inside dmrs's capture range (centre within ~1.5 modules, scale
  within 5-10%)?

The photos are copied to /mnt/backup/Models/dmnn/eval/photos/ (the /tmp
originals are not stable). Corner labels are hand-placed; a small tool for
that is in the steps.

First pass uses predefined crops, not whole photos. Until the multi-scale
pipeline exists (step 10), whole-container frames will score badly for
reasons that are not the model's fault: the codes are too small at 320. So
`eval/crops.json` lists hand-chosen crop rectangles per photo (e.g. one
bin or a row of two or three labels, sized so a code is roughly 40-100 px
across, as in the "F" crop), and the eval harness cuts and resizes those to
320x320. Whole-photo eval comes back once step 10 is done; crops stay as
the regression set.

Corners are labelled once per photo, and each crop's expected result is
derived by geometry, so crop variants cost no labelling. A code is scored
by how much of it is visible (inside the crop and, per the occlusion policy,
not covered):

- at least 50% of its area visible: positive (a miss counts against recall)
- 0-50% visible: ignored (firing or not is not scored; a code cut by the
  frame edge appears whole in another overlapping tile at inference)
- crop contains no code area at all (lid, linear barcode): negative

Crops are not all centred on a code. Each positive crop has seeded jittered
variants (offset up to +-30% of the side, scale 0.8x-1.4x), so codes also
appear off-centre, near an edge, and at different sizes.

Metrics: detection recall at a fixed false-positive-per-frame rate; for
each hit, centre error in modules, scale ratio, orientation error. The
last three are what matter, since the next stage only converges inside a
capture range. Run on the TFLite model, not the torch one.

## Experiments

One factor at a time from a baseline, not a full grid, since each run costs
GPU time. Baseline: RGB with random-gray aug, distractors as negatives.

1. Input: gray vs RGB vs RGB+gray-aug (see "Input" above).
2. Distractor policy, for QR and multi-region (32+) symbols:
   - negative (baseline): a code is present, the model must not fire.
   - ignore: heatmap loss masked around them; the model may fire or not.
   - positive: labelled like a DataMatrix (same heatmap channel), so the
     model finds them too and the later stage rejects them when decode
     fails.
   The hypothesis behind the experiment: training the model to reject
   look-alikes (26x26 vs 32x32, DM vs QR) may cost recall on the real target,
   particularly small, occluded or glare-washed codes, and it may be cheaper
   to let the later stage reject them. The cost of ignore/positive is more
   false candidates for the later stage to spend time on.
   - Compare on the same two numbers for every arm: recall of single-region
     DM (the thing we want; by size, by covered fraction, on the real
     crops) and candidates per frame on distractor-only frames (QR,
     multi-region, lid, linear barcodes). Report both: an arm that gains
     recall by firing on every QR is a different trade, not a win.
   - Keep the recall number honest: score recall against single-region DM
     only in every arm, even the arm that also finds QR.
   - The positive arm needs corner labels for QR and the other 2D codes;
     the dataset's QR annotations are probably polygons like the DM ones
     (to check), the generator can render QR exactly.
   - Option if "positive" wins: a second heatmap channel (class:
     DM-single vs other-2D) lets the consumer filter without a second
     model, at almost no cost, and keeps the recall metric clean.
3. Capture strategy / multi-scale: step 10.

## Input: RGB or gray (open)

Not decided in advance; run both and compare on the eval crops.

- Gray: modules are dark/light, so colour may add little. It is cheaper
  (1 input channel), and if the camera gives YUV the Y plane is free.
- RGB: colour separates things gray merges: blue tape over a code, yellow
  bin vs white label, coloured glare, a neighbour that is the same
  brightness but a different colour as the code's modules.
- Candidates: (a) gray, (b) RGB, (c) RGB trained with random grayscale
  augmentation so one model takes either. Same data, seed and schedule
  for each. Choose on recall and capture-range accuracy for the tape,
  glare and zero-margin cases, not overall AP, since those are where the
  two should differ.
- The input channel count is a config option in the model, so this is a
  flag, not a rewrite. The first conv is a tiny share of the compute, so
  RGB costs little on CPU; the real cost is the conversion if frames
  arrive as YUV.

## Training resolution (decided)

Train at 320x320, the deployment size, so module sizes in pixels match what
the model will see. Reasons: a 512 input costs 2.56x the compute and memory
(~75 vs ~190 img/s on this GPU; batch 16 would no longer fit in the ~1.6 GB
free), and training at 512 then running at 320 rescales every module by
0.625x. 512 would not rescue the whole-bin photos anyway (~2.4 px per
module for a 10x10, still unreadable); the multi-scale pipeline (step 10)
does that.

- Synthetic frames: render at higher resolution and downsample to 320 for
  realistic anti-aliasing. Lay codes out on a ~512 canvas and take random
  320 crops, so codes land off-centre, near an edge, and partly cut,
  naturally.
- Public images (512 sources): random 320 crops, not a resize, to keep
  native module size (resize shrinks ~2.3 px modules to ~1.5 px).
- Scale augmentation (roughly 0.6x-1.6x) so the model tolerates module
  sizes either side of the target.
- Test-time option, free because the net is fully convolutional: run the
  320-trained model at 512 on the pass-1 whole-image downscale and measure
  recall on the bins photos. That costs 2.56x CPU per pass; step 10 decides
  whether it pays.

## Resolution note

The bins photos are 4080x3072. One frame of 320x320 cannot hold a 12-code
photo at useful module size: a code about 60 px across in a 1200 px view is
about 15 px at 320, around 1.5 px per module, below what can be read. So the
deployed pipeline is either a frame crop at a higher native res, or tiles
over a larger image. The model is trained at 320x320 and sees scale
variation so it works on tiles; deciding the capture strategy is a
follow-up, not part of the model.

## Model

CenterNet-style (no NMS in the graph):

- Backbone: depthwise-separable stack or MobileNetV3-small, width ~0.5,
  stride 16, light upsample to stride 4.
- Heads at stride 4 (80x80): 1ch centre heatmap, 8ch corner offsets from
  the centre, 2ch sub-pixel offset.
- Ops limited to conv, depthwise conv, ReLU6/hardswish, resize, add, concat,
  sigmoid, so TFLite (and int8) converts cleanly.
- Peak extraction (3x3 max-pool compare, top-k) and the corners-to-
  (centre, scale, angle) arithmetic run outside the net.

Cost: stride 4 limits how small a code can be and still localise; codes
under ~10 px wide at 320 will be poor. YOLO-nano with pose/keypoints is
the fallback if CenterNet underperforms, at the cost of a larger model.

## Steps

1. [x] Fetch data to /mnt/backup/Models/dmnn/raw (3 zips, ~10.6 GB;
       nearly done)
2. [x] Inspect zip layout and COCO annotations (done: polygons present,
       duplicates, real01 unlabeled; see "What is in the public set")
3. [ ] `dmnn.prepare` (dedupe by filename, rebuild the split by source image group): extract; background/negative pool; DM-free filter
4. [~] Synthetic DM generator: written, geometry verified (see Generator
       status); degradation tuning, cached-render CLI, render/degrade split
       still to do
5. [ ] Eval images copied off /tmp (done). Define eval/crops.json and a
       corner-label tool for those crops
6. [ ] Model, loss (focal on heatmap, L1 on corners/offset, cyclic-min on
       corner order), train loop
7. [ ] Eval harness (see above)
8. [ ] Export: torch -> ONNX -> TFLite (float, then int8 with calibration)
9. [ ] CPU latency of the .tflite; re-run eval on it
10. [ ] Multi-scale inference, written by hand rather than with SAHI (it
       merges axis-aligned boxes, is Python-only, and tiles blindly). Pass 1:
       whole image downscaled to 320 (also try 512 at test time, no
       retraining). Pass 2: for each candidate, crop from
       the full-res image at a scale normalised by the predicted code size
       and re-run, giving the next stage a finer estimate. Fallback for
       codes too small for pass 1: overlapping native-res tiles. Merge on
       corner overlap / centre distance, not box NMS. Measure the fallback's
       recall on the bins photos.

## Licensing

Do not assume the data is CC-BY-SA. What is known:

- The HF card for mapo80/barcodes says CC-BY-SA-4.0, but that is a
  third-party re-upload of the ABBYY benchmark.
- ABBYY's repo (barcode_detection_benchmark) is Apache-2.0, but that covers
  the code. Its README gives no licence for the ZVZ-synth / ZVZ-real
  datasets, which are hosted on Google Drive.
- ZVZ-synth backgrounds come from DDI-100 (MIT as a repo).
- The ZVZ-real images have their own origin; their terms have not been
  checked.

So the CC-BY-SA label on HF is the uploader's claim, not a verified chain,
and whether SA reaches trained weights is not settled law. The plan limits
exposure: positives come mostly from the synthetic generator (our own
rendering), public images serve as backgrounds and negatives, and the
README keeps attribution to the HF set and ABBYY. If the weights are to be
redistributed or used commercially, check the real-image sources first.

Checked 2026-12-12 (HF card, ABBYY and DDI-100 READMEs and LICENSE files; not the Drive
folder or the paper). Cached set v1 uses 2,000 ZVZ-synth pages as backgrounds, no ZVZ-real
photos: 42,090 of 120,000 training frames (35%). The pages are DDI-100 scans of published
books with codes pasted on. The MIT licence of the DDI-100 repository cannot grant rights
to the books' text and art, and ABBYY states no data licence. Before publishing weights,
retrain on procedural backgrounds only; do not publish the photo-background frames.

Done for `dm` the same day (`dmquad/models/dm-proc`). Dropping the photo frames alone was not
enough: false finds on the eval photos went 13 -> 90, because flat rectangles and noise teach
nothing about print. `synth.procedural_bg` now draws text, rules, bars, stamps and metal-like
parts; a main net trained on those frames (set v2, `/mnt/backup/Models/dmnn/synth/v2`) gives 17.
Patch and cascade nets retrained on v2 did not close the small corner gap to the photo-trained
sets.  `all-proc` uses the v2-trained ones, `dm-proc` the plain-procedural ones (chosen on held-out
synthetic frames).

`all-proc`'s main net was then retrained (set v3, 120,000 + 6,000 frames) because it invented
0.48 finds a frame on document pages against 0.05 for `all`, mostly ink stamps and drawings.
`procedural_bg` now also draws stamps, stains, engraving-like drawings and look-alike symbols
(Aztec, PDF417, MaxiCode).  96,000 steps beat 48,000.  On all 6,000 held-out frames at threshold
0.3 it finds as many codes as `all` or more in each kind on document pages (dm .900/.889, multi
.935/.913, qr .983/.971), and is within .003 of it or better on procedural ones.  False finds: 0.093 against
0.051 a frame.  Patch and cascade nets are unchanged.  Scored with `scripts/dense_score.py`.

## First training run (status)

Built: dmnn/data.py (targets: stride-4 Gaussian heatmap, ignore weights for
codes under VIS_MIN, corners relative to the centre, rot90 + gray + degrade
augmentation at load time), dmnn/model.py (94k-parameter depthwise-separable
FPN, conv/ReLU6/nearest-resize only so it converts to TFLite),
dmnn/train.py (focal loss + cyclic-min corner L1 + offset L1, fp32, cosine
schedule for a fixed wall-clock budget), dmnn/eval.py (peak decode, scoring
against positives / ignored / distractors; synthetic val by size and by
pixels per module; the user's crops, base vs jittered vs negative).
Checked: with perfect predictions built from the targets, decode + scoring
recover 385 of 386 codes with zero corner error (the miss is two centres in
one heatmap cell).

Data for run 1 (generator synth-bfa442d019): 100k frames, ids 0-39999 and
40000-49999, 50000-59999 procedural; 100000-149999 and 150000-159999 with
train-split photo backgrounds; validation ids 900000-902999 procedural and
910000-912999 with val-split photo backgrounds. Split across z2, z0 and this
machine; pulled to /mnt/backup/Models/dmnn/synth/v1.

Baseline settings: RGB with 20% random gray, multi-region and QR as
negatives, batch 16, lr 2e-3 cosine, no experiments yet. Throughput is
bounded by the loader (36 ms/sample/process), not the GPU (181 img/s), and
generation competes with it for CPU while both run.

## CPU vs GPU training (planned for the overnight run)

Question: does training on the GPU lose precision relative to the CPU, and
what does the GPU buy? Two measurements, because time and accuracy need
different controls:

1. Same work, two devices. `--steps 4000` (64k samples, lr scheduled by
   steps, same seed and data) as `gpu-4k` on this machine (queue entry in
   scripts/overnight.py) and `cpu-4k` on z2 (40 threads, no GPU; 8 loader
   processes, 28 torch threads). Compare wall time and img/s for the speedup,
   and the final val/crop metrics for precision. The spread to judge
   differences against is base vs base-s2 (same settings, different seed).
   Not bit-identical: the loader's augmentation rng is unseeded.
2. scripts/device_check.py: same initial weights and fixed batches, fp32 on
   both devices. Result (40 steps): step-0 loss agrees to 9e-7 relative (fp32
   rounding), output logits to 5e-5 relative; gradients differ by 1e-3 median
   (cudnn picks different conv algorithms), and the loss curves then drift
   apart (1.7% at step 40, median weight difference 4.6%). That is ordinary
   chaotic divergence of training, not a loss of precision, but this test
   cannot show it; measurement 1 does.

Setup on z2 (not in the repo): venv copied to /tmp/dmnn-gen/tvenv, data to
/tmp/dmnn-gen/v1 (16 GB), eval photos to /tmp/dmnn-gen/eval; tmpfs, so a
reboot clears it.

## Quick runs (2,800 steps each, one seed) and the overnight queue

Equal-step quick runs on the 1050 Ti, data v1 (120k train frames, 6k val):

| run | val recall | val corner err | crop recall | crop corner err |
|---|---|---|---|---|
| base (RGB + 20% gray, distractors negative, cw 2) | 0.54 | 0.160 | 0.88 | 0.174 |
| gray (1-channel net) | 0.48 | 0.169 | 0.88 | 0.154 |
| distractors ignored | 0.59 | 0.175 | 0.85 | 0.149 |
| distractors positive | 0.59 | 0.173 | 0.76 | 0.151 |
| corner weight 5 | 0.50 | 0.156 | 0.82 | 0.149 |

Reading: nothing separates. 33 base crop cases means one code is 3 points;
seed-to-seed spread is unmeasured. Corner error sits at 0.15-0.17 of the
code's side (1.5-1.7 modules on a 10x10) whatever the loss weight, which
points at the stride-4 grid and supports the refine pass. (An earlier
time-budgeted baseline got half the steps because the generators were using
the CPU; time budgets confound runs, so every comparison uses --steps.)

Overnight queue (scripts/overnight.py LANE RUNS_DIR; step budgets; resumable):
- Lane A, 1050 Ti on the dev box, runs/overnight: gpu-4k (4,000 steps, twin
  of cpu-4k on z2), base, gray, dis-ign, dis-pos, base-s1, base-36k
  (12,000 steps each; 36,000 for the last).
- Lane B, P620 on garage (/home/claude/dmnn-run/runs/overnight, pull back
  with rsync): rgb, cw5, w15, base-s2.
Judge a difference against the base / base-s1 / base-s2 spread.

Garage (i5-3470, 4 cores, 31 GB, P620 2 GB, driver 580): measured 141 img/s
for the GPU alone at batch 16, 138 img/s end to end with 3 loader workers
(about 77% of the 1050 Ti), 548 MiB peak. The loader alone does ~57 img/s per
worker when the machine is idle; the earlier 36 ms/sample was measured while
generators were running.

## Overnight results, first batch (12,000 steps unless noted)

Val is 400 held-out synthetic frames (procedural and photo backgrounds);
"rec@fp<=1" is recall at the loosest score threshold that keeps false
positives under 1 per frame; corner error is a fraction of the code's side
(0.1 = 1 module on a 10x10). Crops are the user's 33 base crop cases.

| run | val recall | rec@fp<=1 | val corner | crop recall | crop corner |
|---|---|---|---|---|---|
| base seed 0 / 1 / 2 | .774 / .757 / .792 | .913 / .911 / .916 | .156 / .152 / .159 | .94 / .97 / 1.0 | .131 / .122 / .134 |
| gray | .791 | .928 | .156 | .94 | .115 |
| rgb only | .772 | .920 | .153 | .94 | .120 |
| distractors ignored | .833 | .924 | .156 | .94 | .129 |
| distractors positive | .825 | .863 | .162 | .91 | .128 |
| corner weight 5 | .770 | .911 | .154 | 1.0 | .127 |
| width 1.5 | .833 | .924 | .150 | 1.0 | .128 |

Correction (2026-12-12): the rec@fp<=1 drop for "distractors positive" (.863) is an
artefact of the coarse threshold sweep: at thr 0.1 that run has 1.05 fp/frame, just over
the limit, so the column fell back to thr 0.2. At matched thresholds, recall / fp per frame
is, thr 0.1: gray .928/.94, ignore .924/.84, positive .910/1.05; thr 0.2: .855/.25,
.885/.24, .863/.26. At thr 0.3 the positive arm finds 97% of QR and 87% of multi-region
codes (99 and 197 of them). So locating them costs about 2 points of DM recall against
"ignore" and nothing against "negative" (one seed; QR alone was not tried).

Noise (three base seeds): val recall +-0.02, rec@fp<=1 +-0.003, val corner
+-0.004, crop recall +-0.03. Reading: gray is a small win and skips colour
conversion in deployment; ignoring distractors helps recall at a fixed
threshold; labelling them positive hurts rec@fp<=1; width 1.5 and corner
weight 5 do nothing useful. No lid false positives (neg fp/crop 0) in any run.
Corner error is flat at ~0.15 (val) / ~0.12 (crops) in every run, 2,800 steps
or 12,000: a structural limit (stride-4 grid), not a loss or training-length
problem. Candidates: refine pass (below), stride-2 head, corner keypoints.

CPU vs GPU, equal work (4,000 steps, seed 0): z2 CPU (40 threads) 1,230 s at
52 img/s; 1050 Ti 336 s at ~190 img/s, a 3.7x speedup. Metrics agree within
the seed noise: rec@fp<=1 .711 (CPU) vs .710 (GPU); val recall .603 vs .621;
corner .168 vs .171. No sign the GPU loses precision.

## Whole-photo inference (dmnn/infer.py), quick 4-minute checkpoint

Overlapping 320 tiles (overlap 128) at native resolution, 4 CPU threads, the
user's 3 photos + 2 small crops, 27 labelled codes:
- 336 tiles per 12 MP photo in ~7 s (~48 tiles/s); the earlier 8 tiles/s
  figure was measured on a machine at load 23 and is wrong.
- scale 1: recall .82 at thr 0.3 with 14 false positives; thr 0.4: 21/27 with
  4; thr 0.5: 18/27 with 0. Corner error median 0.139 at every threshold.
- scales 0.5,1 find the F label crop and bins photo 2's last code (24/27 at
  0.3, 19 fp). Adding scale 2 costs 4x the tiles and found nothing more.
- The two blue-tape close-up codes and the 240 px bins-f crop are missed at
  every threshold and scale.
- False positives sit on textured clutter (connector shells, screws, bag
  edges, two printed letters), none on the lid and none on QR/multi-region.

## Where the corner error comes from (gray 12k checkpoint, synthetic val)

scripts/corner_analysis.py and scripts/capture_check.py. Median corner error
(fraction of side) does NOT depend on pixels per module (0.14 at >=8 px/module
vs 0.14 at 3-4), so the stride-4 grid is not the limit. It does depend on
tilt: 0.12 at 0-15 deg, 0.15 at 15-30, 0.21 at 30-45, 0.30 at >=45; and on
visibility (0.19 at 0.5-0.7 visible, 0.14 at >0.9). The error is a continuous
spread (mode 0.10-0.15, 15% above 0.35), not a separate failure mode; the
reflected corner order never fits better.

In the terms the later stage uses (matched codes, n=1,242): centre error
median 0.76 modules (p90 2.0), scale error median 5.1% (p90 18%), angle
error median 8.7 deg (p90 33 deg). Inside centre <= 1.5 modules and scale
<= 10%: 67% (72% at tilt < 15, 46% at tilt >= 45); at scale <= 5%: 44%.
Real crops are easier than this set (corner 0.12).

Refine pass (infer.py --refine N: re-run the same net on a 320 window centred
on each detection at ~80 px code size): median corner error 0.112 -> 0.104
(1 pass) -> 0.102 (2 passes) on the user's photos, +13% time per pass. A small
gain: the same net is not much better on a well-framed code, so the limit is
the regression head, not framing.

CORRECTION to the Output section: the net does not output the L orientation.
The loss takes the best of 4 cyclic corner orders, so which corner is the L
is never trained; the best shift against the canonical order is 0 in only 14%
of detections (2 in 56%). The quad is right up to 90 deg rotation. Open
question for the later stage: does dmrs need the L position, or does it find
it itself? If needed: add a 4-way orientation head trained on the nearest
cyclic shift, or fix the order and drop the cyclic min (costly when the L is
covered).

Next experiments (queued): --rel-loss weights each code's corner loss by
1/size (80 px = 1), because absolute-pixel L1 lets big codes dominate while
the user's 10x10s are small. Lane B (garage): rel-gray, rel-gray-cw5,
gray-s1 (noise for the gray rows), rel-gray-w15. Lane A: stack (gray +
distractors ignored + rel-loss), stack-w15, stack-36k. Further options if
rel-loss does not move tilt-dependent error: a dedicated refine net trained
on centred, jittered 80 px crops (the cascade), or corner heatmaps instead of
regression from the centre cell.

## Rotation is the corner error (diagnosis) and the pose head

Findings on the gray 12k checkpoint (synthetic val, 2,273 matched codes):
- rel-loss (corner loss weighted by 1/size) did nothing: rel-gray val corner
  0.155 vs gray 0.156; 36k steps 0.149; width 1.5 0.150. Not a weighting,
  capacity or training-length problem.
- Clean, large, frontal codes (>= 6 px/module, tilt < 15, visible > 0.9):
  centre error 0.039 of side, scale unbiased (pred/true 0.988), all four
  corners equally wrong (0.12): the quad has the right centre and size but the
  wrong rotation (corner error ~ 0.7 x angle in radians, so 0.117 ~ 9.5 deg,
  matching the measured 8.7 deg median angle error).
- Corner error vs the true in-plane angle mod 90: 0.11 within 15 deg of
  axis-aligned, 0.27 at 15-30 and 60-75, 0.46 near 45 (diamond; > 4 modules
  on a 10x10). The training set is not short of rotated codes (diamond bins
  hold ~20k codes each over the full set; 66% of codes are within 15 deg of
  axis-aligned by design of the generator's upright prior).
- Cause (consistent with the data, not proven): with the best-of-4 cyclic
  loss the output order is free, the net picks an image-space order, and
  which corner is "first" jumps at 45 deg. A regressor cannot represent a
  jump; the error grows toward the jump. Corollary: the L position was never
  trained (best shift 0 in 14% of cases).

Fix, `--head pose` (dmnn/model.py POSE_CH=17, data.pose_target /
pose_to_quad, train.pose_loss, eval.decode(head="pose")): predict
cos4t, sin4t of the code's rotation (4-fold symmetric, exactly continuous),
log size, 8 residuals in the code's own frame (perspective and lens beyond a
perfect square, <= ~0.15 of side step at the wrap), the centre offset, and a
4-way classifier for which corner is the L. The quad is rebuilt as
c + side * (SQ + residual) @ R(t).T. Checked: the targets reproduce the label
quads to 1e-12 px; the rotation features move 0.017 per 0.25 deg over a full
turn. Eval reports orient_acc (L classification accuracy on matched codes).
Mean-corner error and the capture check apply unchanged; the old head stays
for comparison (--head corner).

Queue (restructured): lane A: pose-ign (gray + distractors ignored + pose;
compare to stack), pose-ign-w15, pose-ign-36k. Lane B (garage): pose-gray
(compare to gray), pose-gray-s1 (noise), pose-gray-cw5. Each lane waits for a
running trainer before starting.

### Result of the pose head: the ordering hypothesis was wrong

First pose runs reported corner error 0.644; that was a bug (Net.head, the
trunk module, shadowed my head-kind string, so every eval decoded the 17 pose
channels as corner offsets; fixed by renaming to head_kind; scripts/reeval.py
rescores a checkpoint). Rescored correctly, pose-ign has the same profile as the
corner head: val corner error 0.161; by angle mod 90: 0.135 (0-15), 0.27
(15-30), 0.46 (30-45), 0.48 (45-60), 0.27, 0.12 (75-90). The same profile
holds on the TRAINING frames, and the L classifier is at chance (orient_acc
0.253). The training loss plateaus after ~2,000 steps.

Looking at examples, the predicted quads are axis-aligned squares with about
the right centre and size, for every code that is turned (labels follow the
codes correctly). A square kept upright while the code is rotated by d has
corner error ~0.7 d (rad): 0.27 at 22 deg, 0.54 at 45, which is the profile.
So neither head has learned rotation, even on data it trains on. The corner
ordering jump was not the cause. What is left: the features at the centre cell
do not carry orientation (capacity, receptive field, or the dense formulation
itself), or the rotation signal is swamped by the other losses. Tests queued
or planned:
- pose-gray-w3 (6,000 steps, width 3): does a much wider net learn rotation?
  The training log now prints the pose loss terms (ang, sc, res, or); ang is
  L1 on (cos4t, sin4t), chance ~0.64, so it shows directly whether rotation is
  being learned.
- A second-stage net on a code-centred, scale-normalised crop (the cascade;
  planned in step 10 already): a patch net sees only one code at a fixed size
  and can spend all its capacity on rotation and corners. It trains from the
  cached frames (jittered crops around each labelled code, no regeneration).

### Corner error by code size, and tile size (2026-12-11)

scripts/corner_by_size.py, 1,500 synthetic val frames, thr 0.3. Median corner
error in modules (fraction of side x n); share of matched codes within 1 module:

| run | 10x10 | 14x14 | 18x18 | 26x26 | within 1 module, all sizes |
|---|---|---|---|---|---|
| gray (12k steps) | 1.52 (23%) | 2.02 | 2.52 | 3.44 | 12.6% |
| pose-ign-w15 | 1.31 (30%) | 1.72 | 2.46 | 4.13 | 16.1% |
| pose-gray-w3 (6k steps) | 1.40 (21%) | 1.83 | 2.47 | 3.31 | 11.2% |

The error is roughly constant as a fraction of the side (0.12-0.16), so it grows
with code size in modules. For 10x10 codes (the ones that matter) the best is 1.3
modules; only 20-30% of 10x10 codes are within one module. The dense detector as
trained is not close to the goal; this is the case for the patch-net stage.

Tile size (mode tiles, gray checkpoint, 5 photos / 27 codes, overlap 128; the net
is fully convolutional so any tile works, no retraining):

| tile | passes | area run / image | GPU s (P620) | CPU s (4 thr, i5-3470) | recall | fp @0.3 | corner |
|---|---|---|---|---|---|---|---|
| 320 | 1012 | 2.74x | 3.76 | 11.6 | 25/27 | 14 | 0.112 |
| 448 | 393 | 2.09x | 2.67 | - | 25/27 | 12 | 0.113 |
| 640 | 146 | 1.58x | 2.16 | 6.7 | 25/27 | 12 | 0.112 |
| 960 | 62 | 1.51x | 2.04 | - | 25/27 | 12 | 0.112 |
| 1280 | 38 | 1.65x | 2.17 | - | 25/27 | 11 | 0.112 |

Larger tiles cost no accuracy and cut time by 1.7-1.8x (overlap waste falls from
2.7x to 1.6x); gains flatten past 640. Use tile 640 (--tile 640) as the default for
whole-photo inference. Not yet tried: training at larger canvases.

### Stage 2: the patch net (dmnn/patch.py), first results

A 0.92 M-parameter net takes a 128 px gray patch cut around a detection (rotated by
any angle, scaled so the code's estimated side is 64 px) and predicts the pose
(cos4t, sin4t, log side, centre offset, 8 residuals) plus a "single-region DM" score.
Loss = the metric (corner distance / side, min over 4 cyclic orders) + small pose terms.
Trains from the cached frames: centre jitter ~12% of the side, scale +-30%, random
rotation; 25% negatives (multi-region/QR and background). 1,250 patches/s on the 1050 Ti.

8,000 steps (7 min), synthetic val (jittered patches around true codes):
median corner error 0.099 of the side (dense best: 0.15); 10x10: median 0.97 modules,
52% within one module (dense: 1.3-1.5 modules, 23-30%). Error was still falling
(0.174, 0.127, 0.106, 0.099 at steps 2k-8k). Score: median 0.97 on positives, 0.03 on
negatives, 91% accurate at 0.5.

End to end on the 5 real photos (27 codes; dense gray checkpoint, tiles 640,
scales 0.5,1, then one patch pass): corner error median 0.111 -> 0.070, p90 0.163 ->
0.098. A second or third pass adds nothing (0.071, 0.068). Recall unchanged (25/27).
Dropping detections with patch score < 0.5 removes only 1-2 of 14 false positives
(they are clutter that looks code-like to this net too): a filter, not a fix.

Long runs (z0, 120k steps each, side by side): patch-w1 and patch-w2 (width 2);
results under runs/patch-w*. Next: end-to-end by code size, then hard negatives
(clutter patches) for the score.

### Stage 2 hard negatives: what mining the dense net's false positives gives

scripts/mine_hardneg.py (dense gray checkpoint, 25,200 frames, thr 0.1) found 40,689
"false positives". Only 15% are background; 30% sit within 0.7 of a side of a real
single-region code (a mislocalised detection of a real code: labelling it negative
contradicts the patch net's job and dropped the positive score 0.98 -> 0.93); 41% are
multi-region / QR (already sampled as negatives). Keeping only detections > 1 side from
any code (6,198) trains fine: hard negatives rejected at 0.5 go 20% -> 27%, positives
and corner error unchanged. On the 5 real photos, 14 false positives: 12 survive a
patch-score >= 0.5 filter without mining, 11 with it. True codes all score >= 0.977
(baseline) but a cut there would also drop many synthetic positives and is set on 27
codes, so no threshold is chosen. Synthetic frames lack the real clutter (connector
shells, screws, bag edges) behind the false positives, so mining cannot reach it. What
would: clutter-only photos (no codes) as training negatives, kept apart from the eval
set. Not essential, since dmrs rejects candidates that do not decode.

### Quantisation (simulated; no TFLite toolchain installed yet)

scripts/quantsim.py (patch net) and scripts/quantsim_dense.py (dense net): BN folded, int8
weights per output channel, every ReLU6 output rounded to 8 bits over [0, 6], top-down adds
and output tensors calibrated on training-style data. This shows the accuracy cost, not the
speed (no CPU here has AVX2, so int8 speed must be measured on the target machine).

Patch net (8k-step checkpoint, synthetic val): fp32 corner error 0.0991, 10x10 0.969 modules.
int8 with ONE range for the 14 outputs: 0.1044, 1.031 modules (the offsets live at +-0.3 of
a side, but the shared range is -5.2..6.6 because of the score logit: step 0.046 = ~3 px).
int8 with THREE output tensors (cos4t/sin4t; log side, offsets, residuals; score logit): 0.0990,
0.973 modules, i.e. lossless. Export the patch net with three outputs (slice the last linear).

Dense net (gray checkpoint): int8 recall 0.787 vs 0.791, corner 0.155 vs 0.157, same 25/27
on the real photos, corner 0.111 -> 0.110. False positives per synthetic frame rose
0.068 -> 0.33, but that is plateau ties: 8-bit heatmap logits make neighbouring cells of
one code equal, so the max-pool peak test fires on several. After merging duplicates
(infer.merge): 0.048 fp32, 0.052 int8; recall 0.791 vs 0.783. A quantised deployment must
merge (or break ties); the tiled whole-photo path already does.

### TFLite export and latency (real, not simulated)

Torch -> Keras rebuild (scripts/tfl_weights.py, tfl_build.py; BN folded, explicit padding
because torch pads stride-2 convs symmetrically and TF 'same' does not, first Linear's
columns permuted for NHWC flatten, outputs split so each has its own int8 range) -> TFLite
float and full-integer int8 (300 / 2000 calibration images, uint8 input). Keras matches
torch to 1e-6 (patch) and 8e-6 (dense). TFLite reorders outputs: select by width.
Environment: /mnt/backup/Models/dmnn/tfvenv (Python 3.12, TensorFlow 2.20); evals run
through a pipe to a worker (scripts/tfl_run.py, tfl_eval.py) so dmnn/ code is unchanged.

Accuracy (same evals as torch):
- patch net, 8k ckpt, 1,649 synthetic positives: median corner error torch 0.0991,
  TFLite float 0.0991, TFLite int8 0.0993 (within 1 module 28.2 / 28.2 / 28.4 %).
- dense gray net, tile 320: synthetic val recall 0.791 / 0.791 / 0.791, corner 0.1565 /
  0.1565 / 0.1547; photos 25/27 hits each, corner 0.1122 / 0.1122 / 0.1129. int8 fp per
  frame 0.27 vs 0.068 is the heat-plateau tie artefact (merge fixes it, see above).

Latency on the dev box (E5-1650: AVX, no AVX2), ms per invoke, median:

| model | 1 thread | 2 | 4 |
|---|---|---|---|
| dense 320x320 float (390 KB) | 5.9 | 3.3 | 2.4 |
| dense 320x320 int8 (174 KB) | 10.4 | 6.8 | 4.1 |
| patch 128x128 float (3.6 MB) | 1.0 | 0.7 | 0.4 |
| patch 128x128 int8 (969 KB) | 1.8 | 1.1 | 0.8 |

On a CPU without AVX2, int8 is ~1.8x SLOWER than float (XNNPACK's int8 kernels want
AVX2 / VNNI / NEON dot-product; float uses AVX). Deploy float here. int8 is accuracy-safe
(patch lossless, dense needs merge) and 2-4x smaller, so keep both files and measure on
any AVX2/VNNI or ARM target before choosing. Dense float is ~170 tiles/s on one thread;
a 640 tile costs about 4x a 320 tile.

Second CPU, with AVX2 (tangerine: Xeon E3-1225 v5, Skylake, AVX2 + FMA, no AVX-512 / VNNI;
LiteRT interpreter, ai-edge-litert, in ~/dmnn-run/litert there), ms per invoke, median:

| model | 1 thread | 2 | 4 |
|---|---|---|---|
| dense 320x320 float | 2.35 | 1.39 | 0.94 |
| dense 320x320 int8 | 4.43 | 2.67 | 1.70 |
| patch 128x128 float | 0.38 | 0.24 | 0.20 |
| patch 128x128 int8 | 0.75 | 0.47 | 0.32 |

int8 is ~1.9x slower than float here too, so "int8 needs AVX2" was not the explanation.
Tried: the dense graph's upsample lowered by Keras to 30 shape/tile/concat ops chopping the
XNNPACK delegate into 4 pieces (now one RESIZE_NEAREST_NEIGHBOR each, scripts/tfl_build.py;
no speed change, outputs unchanged); patch net with int8 input, per-tensor weights, float
output: 0.73-0.75 ms vs float 0.38, no change. Conclusion for this architecture (many small
depthwise / 1x1 layers, ~100k params): XNNPACK's int8 path loses to fp32 on both CPUs here.
Unknown: VNNI (Ice Lake+), Arm dot-product. Float is the deployment format until a target
shows otherwise; int8 files stay accuracy-validated for that day.

### Dense net trained at 640 (2x2 mosaics): no gain

data.SynthDataset(mosaic=2) / train.py --mosaic 2: each sample is a 2x2 mosaic of cached
frames (640 px input, 160x160 heatmap), labels shifted into place (checked by drawing),
bs 4 mosaics = 16 frames/step, 12,000 steps, gray: same frames, steps, lr as the 320 baseline
(`gray`). 17 min on the 1050 Ti (~185 frames/s; the net is fully convolutional, nothing else
changed). Scored on the same 400 mosaic composites and your photos (scripts/compare_mosaic.py):

| | 320-trained | 640-trained |
|---|---|---|
| 640 mosaic val, recall / fp per composite at thr 0.3 | 0.797 / 0.415 | 0.773 / 0.258 |
| recall at ~10 / ~3.5 / ~0.1 fp per composite (sweep) | 0.94 / 0.92 / 0.73 | 0.94 / 0.92 / 0.71 |
| corner error, val | 0.1553 | 0.1524 |
| photos, tile 640: hits / fp / corner | 25/27, 14, 0.1114 | 25/27, 12, 0.1116 |
| real crops, base recall / jitter fp per crop | 31/33, 0.18 | 32/33, 0.10 |

Same operating curve (the 640 net's scores sit slightly lower at a given threshold, which
reads as fewer fp and less recall at thr 0.3 but is the same trade); same corner error.
Seed spread of the 320 baseline is +-0.02 recall, so nothing here is outside noise.
This does not rule out training at 640: 12,000 steps is undertrained (recall still rises at
24k-36k), one seed, and a mosaic of unrelated 320 frames shows the net no larger scene or
code. It shows only that stitched canvases gain nothing at this budget. Not adopted; infer at
tile 640 for speed (see above). Related limit: synth.render caps a code at half the frame
(160 px), so very large close-ups are found only after shrinking. Widen at the next regen,
and test native 640 scenes then.

### Stage 2 at 120,000 steps (z0, ~1.6-1.7 h each): the corner goal is met

patch-w1 (0.91 M params) and patch-w2 (width 2, 3.6 M), bs 8 patches x K=8, lr 2e-3 cosine.
Checkpoints: /mnt/backup/Models/dmnn/runs/patch/w{1,2}/ckpt.pt (+ results.json, logs).

Synthetic val (3,298 positives), median corner error as a fraction of side / in modules:

| | 8k steps (7 min) | w1, 120k | w2, 120k |
|---|---|---|---|
| median, fraction of side | 0.099 | 0.0461 | 0.0444 |
| p90 | 0.233 | 0.115 | 0.116 |
| within 1 module | 28% | 68% | 68% |
| within half a module | | 33% | 36% |
| score, pos / neg median | 0.97 / 0.04 | 0.999 / 0.004 | 0.995 / 0.003 |

By code size (w1, median modules / share within 1 module): 10x10 0.45 / 92%, 12 0.50 / 86%,
14 0.55 / 80%, 16 0.70 / 74%, 18 0.84 / 58%, 20 1.02 / 48%, 22 1.07 / 45%, 24 1.22 / 36%,
26 1.56 / 20%. The error is still ~constant in fractions of a side (0.04-0.06), so it grows
with module count; the 10x10-18x18 codes of interest are inside one module, 20x20+ are not.

End to end on your 5 photos (dense gray net, tile 640, scales 0.5 and 1, 25/27 found, 14 fp):
median corner error 0.111 -> 0.070 (8k patch net) -> **0.032** (w1, one pass) / 0.031 (w2);
p90 0.163 -> 0.098 -> **0.049** (w1) / 0.043 (w2). 0.032 of a side is 0.3 module on a 10x10,
p90 0.5 module. A second pass does not help (w1 0.035, w2 0.029). Width 2 is 4% better on
val and ~7% at p90 on the photos for 2.2x the size; keep width 1.

TFLite (patch-w1; synthetic val 1,649 positives): torch fp32 0.0471, TFLite float 0.0471,
int8 0.0478 (within 1 module 65.6 / 65.6 / 65.8 %). Float 0.97 ms (E5-1650) / 0.38 ms
(AVX2 Skylake) per patch per thread; int8 1.8 / 0.75 ms, slower as before.

Cost per frame at deployment: dense at tile 640 (about 4x a 320 tile, ~9-23 ms single thread
depending on CPU) plus ~1 ms per candidate for the patch pass.

Not yet checked: false positives (14 on the photos; the patch score removes only 1-2), codes
the dense net misses (2 of 27), larger codes, dmrs decode rate on the refined corners.

### Final validation: decode the codes from our quads (dmrs and zxing)

scripts/dmrs_eval.py and scripts/zxing_eval.py. For each of the 27 hand-labelled single-region
codes (25 found by the dense net at thr 0.2, tile 640, scales 0.5 and 1): turn the quad into
an upright square (perspective warp; dmrs: 3 modules of margin and the true size n; zxing: a
fixed 120 px side, no module count, no priors) and decode.

| quads from | dmrs, unique read | zxing, read |
|---|---|---|
| hand labels (upper bound) | 21 / 27 | 11 / 27 (zxing on the whole photo: 12 / 27) |
| dense net only | 3 / 25 | 3 / 25 |
| dense + patch-w1 (1 pass) | **20 / 25**, 20 agree with the label read | **11 / 25** |
| no warp, dmrs given centre + side/n, strategy grid | 2 / 25 | |
| no warp, strategy affine (dmrs's own search) | 19 / 25, 2.1 s per code | |

The patch net's quads are as good as hand-labelled ones for both readers (corner error 0.032
of a side vs the dense net's 0.111). Warp + grid costs ~0.1 s per code vs 2.1 s for the affine
search on the unwarped photo. Texts read: 9001-9013 on the second bins photo, 9001-9010 on the
first (zxing reads none of the first photo's codes; dmrs reads 8 of 10). Not read by anyone
from the labelled quads: first photo codes 8 (all modes) and the covered / blue-tape codes;
several are "ambiguous" (dmrs finds more than one text). The size was the true n; picking n
blind (scripts/dmrs_eval.py --sizes blind) is not measured yet.

## Risks

- /mnt/backup was mounted noexec, which stops torch's .so files loading
  from a venv there. The user remounted it with exec (the mount options
  are not persistent unless fstab changed; if torch fails with "failed to
  map segment", check `findmnt /mnt/backup`).
- Extra CPU machines (passwordless ssh): z0 (32 cores, 62 GB; root disk
  full, use its 32 GB tmpfs /tmp for transient output) and z2 (40 cores,
  94 GB, 471 GB free). No GPU, no /mnt/backup. Use for frame generation
  and other CPU jobs (z2 now has rsync): copy the dmnn package, build a small venv (numpy,
  opencv-python-headless, zxing-cpp; no torch), generate by seed range into
  local disk, pull results to /mnt/backup/Models/dmnn/. Seeds are
  deterministic, so ranges can be split across hosts and re-run.
  Setup done (venv is a throwaway in tmpfs: lost on reboot, rebuild takes
  one command, no network, from the uv cache on the backup disk):
  - build: UV_CACHE_DIR=/mnt/backup/Models/dmnn/cache/uv uv venv --python
    3.13 /tmp/dmnn-gen/venv; uv pip install --offline numpy
    opencv-python-headless zxing-cpp
  - copy venv and the uv interpreter dir (~/.local/share/uv/python/
    cpython-3.13.12-linux-x86_64-gnu) to the same absolute paths on the
    host (venvs are not relocatable), plus the minor-version symlink
    cpython-3.13-linux-x86_64-gnu that bin/python goes through (z2 needed
    it created; z0 already had its own 3.13.13). rsync to z0; the first
    copy to z2 went over tar (it had no rsync then; it does now). Code goes
    to /tmp/dmnn-gen/code (rsync -a --delete dmnn scripts).
  - measured frame generation (scripts/bench_gen.py N PROCS). Throughput
    saturates at about the physical core count; hyperthreads only add
    contention (before the optimisation pass; z2: 10 procs 19.8/s, 20 -> 28.4, 40 ->
    25.8; z0: 8 procs 14.2/s, 16 -> 14.3, 32 -> 10.9). z0 is capped near 14-15 frames/s even
    with two NUMA-pinned 8-process runs (7.5 each), so the cap is not NUMA
    locality; suspects are aggregate memory bandwidth (z0 has RDIMMs, z2
    UDIMMs, similar counts but different ranks/slots) or all-core clock
    (undetermined; needs dmidecode/root). Hosts: both are dual-socket Ivy
    Bridge Xeons (z0 E5-2650v2, 16 cores; z2 E5-2690v2, 20 cores), this
    machine an E5-1650 (6 cores). Use procs = physical cores: z0 ~8, z2 ~20,
    here ~6 (see the Generator status numbers, after the optimisation
    pass: 21.7 + 49.5 + 16.6 frames/s). The
    generator itself is memory-bound (many passes over 640x640 float
    arrays; full-resolution blurs in soft_poly_mask, illumination,
    procedural_bg dominate); building masks and shading at low resolution
    would raise every host's ceiling.
- Python 3.14 is the system default; the venv uses 3.13 because TFLite
  tooling lags.
- GTX 1050 Ti (Pascal): venv uses the cu126 torch wheels; CPU training is
  the fallback. Measured on a stand-in net at 320x320, batch 8 (scripts/
  bench_device.py): GPU fp32 ~43 ms per training step (~187 img/s), CPU
  (6 torch threads) ~376 ms (~21 img/s), about 9x. fp16 autocast is
  slower on this card (~89 img/s; Pascal has very slow fp16), so train in
  fp32.
- The GPU is also the display GPU. The desktop holds ~2.9 GB of the 4 GB,
  leaving ~1.1 GB, so batch 32 at 320x320 runs out of memory (and with
  cudnn.benchmark on, crawls instead of failing). With Chrome closed (~2.4 GB used by the
  desktop), the stand-in net fits at batch 32: ~170 / 184 / 194 img/s at
  batch 8 / 16 / 32, so the GPU is saturated and batch size is a training-
  dynamics choice, not a speed one. Default batch 16 for margin (the real
  model needs more memory than the stand-in); accumulate gradients for a
  larger effective batch; keep cudnn.benchmark off. The synthetic data
  loader must supply ~190 img/s to keep the GPU busy.
- Disk: root has about 3 GB free. Nothing large on it; set TMPDIR to the
  backup disk for big jobs.

## Corner error by stage (2026-12-14)

`scripts/stage_errors.py`, 2,000 held-out frames and the 27 photo codes, `all` and `all-proc`.

- The patch net limits corner error, not the dense start: from the labelled quad it does about
  as well.  Running the patch pass twice changes nothing.
- Its error is roughly a fixed fraction of the side, so modules grow with the symbol.  Whole,
  uncovered codes over one module off (`all-proc`): 1.5% at 10x10, 9% at 12-18, 20% at 20-26,
  35% multi-region.  Counting cut-off and covered codes inflates these a lot.
- Blurring the patch hurts large codes.  One colour channel is no better than gray (blue is
  worse); synthetic frames have no chromatic aberration, so this says nothing about lenses.
- Averaging four quarter turns of the patch helps a little (multi 35% -> 31%) at 4x patch cost.
- Photo exception: taped code 093704/1 starts 5 modules off and ends 3.7 off (`all-proc`).

## Packaged sets (2026-12-14)

`dmquad/models` ships only the sets trained on rendered frames, renamed: `dm-proc` -> `dm`,
`all-proc` -> `all`.  Earlier sections use the old names.  `scripts/export_onnx.py` now stores
patch and cascade weights as int8 (`scripts/quantize_onnx.py`).  The photo-trained exports, and
float copies of the shipped ones, are in `/mnt/backup/Models/dmnn/dmquad-exports`.

The code and the shipped weights are MIT (`LICENSE`).  All six shipped nets were checked: rendered
frames only, and no starting weights from a photo-trained net.
