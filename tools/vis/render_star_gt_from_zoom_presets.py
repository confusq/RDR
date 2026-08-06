#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRESET_FILE = REPO_ROOT / "qual_mining" / "qual_figures" / "star_results_zoom_presets_v2.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render STAR GT OBB figures from precomputed zoom presets."
    )
    parser.add_argument("--img-dir", required=True, help="STAR image directory")
    parser.add_argument("--roidb-file", required=True, help="STAR-SGG-with-attri.h5")
    parser.add_argument("--dict-file", required=True, help="STAR-SGG-dicts-with-attri.json")
    parser.add_argument("--image-file", required=True, help="STAR_image_data_v1.json")
    parser.add_argument("--preset-file", default=str(DEFAULT_PRESET_FILE), help="Precomputed zoom preset json")
    parser.add_argument("--output-dir", required=True, help="Directory for rendered figures")
    parser.add_argument("--case", action="append", default=[], help="Case name to render. Repeatable. Default: all")
    parser.add_argument("--show-class-labels", dest="show_class_labels", action="store_true", help="Draw class labels.")
    parser.add_argument("--no-show-class-labels", dest="show_class_labels", action="store_false", help="Do not draw class labels.")
    parser.set_defaults(show_class_labels=True)
    parser.add_argument("--label-scope", choices=("full", "zoom", "both"), default="zoom")
    parser.add_argument(
        "--use-preset-label-objects",
        action="store_true",
        help="Draw class labels only for preset selected_object_indices.",
    )
    parser.add_argument("--show-instance-tags", action="store_true", help="Draw relation-linked instance tags such as ship1.")
    parser.add_argument("--instance-tag-color-mode", choices=("class", "relation"), default="class")
    parser.add_argument("--zoom-max-size", type=int, default=0, help="Pass through to vis_star_dataset_obb.py")
    parser.add_argument("--full-max-size", type=int, default=0, help="Pass through to vis_star_dataset_obb.py")
    parser.add_argument("--show-gt-relations", action="store_true", help="Render GT relation overlay and relation panel")
    parser.add_argument("--hide-relation-edges", action="store_true", help="Hide relation edges but keep instance tags")
    parser.add_argument("--gt-rel-scope", choices=("zoom", "full", "both"), default="zoom")
    parser.add_argument("--max-relations", type=int, default=0, help="Pass through to vis_star_dataset_obb.py")
    parser.add_argument("--hide-negative-preds", action="store_true")
    parser.add_argument("--rel-config", default=None, help="Optional semantic relation config")
    parser.add_argument("--rel-group", default=None, help="Optional relation group name")
    parser.add_argument("--predicate-name-style", choices=("short", "full"), default="short")
    parser.add_argument("--relation-report-dir", default=None, help="Optional directory for per-case GT relation reports")
    parser.add_argument(
        "--use-preset-selected-objects",
        action="store_true",
        help="Filter GT relation/tag/report export to preset selected_object_indices.",
    )
    parser.add_argument(
        "--use-preset-focus-relations",
        action="store_true",
        help="Filter GT relation/tag/report export to preset focus_gt_relations in preset order.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preset_file = Path(args.preset_file).expanduser().resolve()
    payload = json.loads(preset_file.read_text(encoding="utf-8"))
    requested = set(args.case or [])
    cases = [case for case in payload["cases"] if not requested or case["name"] in requested]
    if not cases:
        raise ValueError(f"No matching cases found in {preset_file}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    relation_report_dir = None
    if args.relation_report_dir:
        relation_report_dir = Path(args.relation_report_dir).expanduser().resolve()
        relation_report_dir.mkdir(parents=True, exist_ok=True)

    vis_script = REPO_ROOT / "tools" / "vis" / "vis_star_dataset_obb.py"

    for case in cases:
        x1, y1, x2, y2 = [int(v) for v in case["zoom_rect"]]
        out_png = output_dir / f"{case['name']}.png"
        cmd = [
            sys.executable,
            str(vis_script),
            "--img-dir",
            args.img_dir,
            "--roidb-file",
            args.roidb_file,
            "--dict-file",
            args.dict_file,
            "--image-file",
            args.image_file,
            "--image-id",
            str(int(case["image_id"])),
            "--output",
            str(out_png),
            "--with-zoom",
            "--zoom",
            str(x1),
            str(y1),
            str(x2),
            str(y2),
            "--coord-frame",
            "loader6000",
            "--show-legend",
            "--legend-mode",
            "present",
        ]
        if args.show_class_labels:
            cmd.extend(["--show-labels", "--label-scope", args.label_scope])
            if args.use_preset_label_objects and case.get("selected_object_indices"):
                cmd.append("--label-object-indices")
                cmd.extend([str(int(v)) for v in case["selected_object_indices"]])
        if args.zoom_max_size > 0:
            cmd.extend(["--zoom-max-size", str(int(args.zoom_max_size))])
        if args.full_max_size > 0:
            cmd.extend(["--full-max-size", str(int(args.full_max_size))])
        if args.show_gt_relations:
            cmd.append("--show-gt-relations")
        if args.show_instance_tags:
            cmd.append("--show-instance-tags")
            cmd.extend(["--instance-tag-color-mode", args.instance_tag_color_mode])
        if args.show_gt_relations or args.show_instance_tags or relation_report_dir is not None:
            cmd.extend(
                [
                    "--gt-rel-scope",
                    args.gt_rel_scope,
                    "--max-relations",
                    str(int(args.max_relations)),
                    "--predicate-name-style",
                    args.predicate_name_style,
                ]
            )
            if args.hide_negative_preds:
                cmd.append("--hide-negative-preds")
            if args.hide_relation_edges:
                cmd.append("--hide-relation-edges")
            if args.rel_config:
                cmd.extend(["--rel-config", args.rel_config])
            if args.rel_group:
                cmd.extend(["--rel-group", args.rel_group])
            if args.use_preset_selected_objects and case.get("selected_object_indices"):
                cmd.append("--focus-object-indices")
                cmd.extend([str(int(v)) for v in case["selected_object_indices"]])
            if args.use_preset_focus_relations and case.get("focus_gt_relations"):
                for rel_spec in case["focus_gt_relations"]:
                    cmd.extend(["--focus-relation", str(rel_spec)])
            if relation_report_dir is not None:
                cmd.extend(
                    [
                        "--relation-report",
                        str(relation_report_dir / f"{case['name']}_gt_relations.md"),
                    ]
                )

        printable = subprocess.list2cmdline(cmd)
        print(f"[case] {case['name']} image_id={case['image_id']}")
        print(f"  zoom_rect={tuple(case['zoom_rect'])}")
        print(f"  output={out_png}")
        print(f"  cmd={printable}")
        if args.dry_run:
            continue
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
