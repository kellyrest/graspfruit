# Third-party notices

GraspFruit source code is MIT licensed. The following bundled assets and
optional dependencies are not relicensed by that MIT license.

## Bundled robot assets

- Universal Robots UR5e model, sourced from Google DeepMind MuJoCo Menagerie.
  Its license is retained at
  `graspfruit/assets/menagerie/universal_robots_ur5e/LICENSE`.
- Robotiq 2F-85 model, sourced from Google DeepMind MuJoCo Menagerie. Its
  license is retained at `graspfruit/assets/menagerie/robotiq_2f85/LICENSE`.
- Menagerie source revision used during preparation:
  `da76818e269b82289eba39808e2fb91d679d6994`.

## Bundled YCB-derived assets

Apple (`013_apple`), banana (`011_banana`), and pear (`016_pear`)
visual/collision assets are
derived from the YCB Object and Model Set through the `ai-habitat/ycb` mirror,
which marks the dataset CC BY 4.0. Exact revision, identifiers and checksums
are recorded in `graspfruit/assets/ycb/manifest.json`.

## Downloaded at setup/runtime

- SAM2 is provided by Meta under Apache-2.0 and is installed from its official
  repository at the revision pinned in `scripts/setup_windows.ps1`.
- GraspNet baseline, GraspNetAPI and `checkpoint-rs.tar` follow their official
  licenses. GraspNet baseline/checkpoint are restricted to non-commercial
  research use. They are not redistributed by this repository.

This notice is informational and not legal advice. Review upstream license
files before redistribution or commercial use.
