# Evaluation dataset – Sfrido

Dataset created by the team on a vertical panel saw, used to evaluate the program (see the main README).

## Content

    ciliegio/
    ├── calibration_829_522_<n>.jpg   the calibration sample (829 × 522 mm cherry panel) in 2 positions
    ├── pieces_to_measure/            18 frames of the test piece: frame_<n>_ciliegio.jpg
    └── ground_truth.csv              size of the piece measured by hand

A session folder is an ordinary input folder of the program (calibration files + `pieces_to_measure/`) plus `ground_truth.csv`, so it can be measured directly:

    python main.py dataset/ciliegio

## Acquisition

| | |
|---|---|
| Camera | <telefono/camera>, 7680 × 4320, fixed on a support, never moved during the session |
| Calibration | 829 × 522 mm cherry (*ciliegio*) sample, measured with the same tape measure as the pieces, in 2 positions over the working area |
| Pieces | 1 piece, cherry wood |
| Frames | 18 still frames extracted from a video (`frame_<n>` = frame number), with the piece in different positions along the rail |
| Format | JPG, full resolution (about 6.5 MB per frame) |

| piece | material | long × short (mm) | frames |
|---|---|---|---|
| P1 | cherry | 829 × 522 | 18 |

## Ground truth

`ground_truth.csv`, separator `;`, one row per physical piece:

| column | meaning |
|---|---|
| `piece_id` | P1 |
| `long_mm`, `short_mm` | sides measured with a tape measure (resolution 1 mm) |
| `ref_uncertainty_mm` | 1.0 mm, the resolution of the tape measure |
| `material` | material and colour |
| `source` | empty: measurements are matched to the piece by size |
| `notes` | free text |

## Selection of the frames

<Quanti fotogrammi avete estratto dal video e con quale criterio avete scelto i 18, ad es. scartati quelli mossi o con il pannello in movimento.>