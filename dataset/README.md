# Evaluation dataset – Sfrido

Dataset created by the team on a vertical panel saw, used to evaluate the program (see the main README).

## Content

    <nome_sessione>/
    ├── calibration_<lato1>_<lato2>_<n>.jpg   the calibration sample (<lato1> × <lato2> mm <materiale>) in <N> positions
    ├── pieces_to_measure/                    <N> photos of the <N> test pieces: P<piece>_<n>.jpg
    └── ground_truth.csv                      size of every piece measured by hand

A session folder is an ordinary input folder of the program, so it can be measured directly:

    python main.py dataset_snello/<nome_sessione>

## Acquisition

| | |
|---|---|
| Camera | <telefono/camera>, <risoluzione>, fixed on a support, never moved during the session |
| Calibration | <lato1> × <lato2> mm sample, measured with the same tape measure as the pieces, in <N> positions over the working area |
| Pieces | <N> pieces, <materiali>, sides from <min> to <max> mm |
| Photos | <N>–<N> per piece, in different positions along the rail, horizontal and rotated by 90° |
| Format | <formato originale>, converted to JPG quality 92 at full resolution |

| piece | material | long × short (mm) | photos |
|---|---|---|---|
| P1 | <materiale> | <lungo> × <corto> | <n> |

## Ground truth

`ground_truth.csv`, separator `;`, one row per physical piece:

| column | meaning |
|---|---|
| `piece_id` | P1, P2, …: the same prefix as the photo names |
| `long_mm`, `short_mm` | sides measured with a tape measure (resolution 1 mm) |
| `ref_uncertainty_mm` | 1.0 mm, the resolution of the tape measure |
| `material` | material and colour |
| `source` | empty: measurements are matched to the pieces by size |
| `notes` | free text |

## Selection of the photos

<Quante foto avete scattato e con quale criterio le avete scelte, ad es. scartate quelle mosse, con un bordo coperto o con una mano sul pannello.>