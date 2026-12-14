"""Builds tests/fixtures/smoke_corpus/: three small synthetic bundles in the /paper2research layout.

Run ``python tests/fixtures/make_smoke_corpus.py`` after changing the content below, and commit the output.
The bundles are invented. They exist so the tests and the offline pipeline do not depend on the text2sign corpus.

Each bundle is a list of pages; each page is a list of blocks. The markdown and the page texts come from the same blocks,
so a quote from a section is always found on its page (the citation check relies on that).

  ("h1" | "h2", text)         heading
  ("p", text)                 paragraph
  ("table", caption, rows, side)   markdown pipe table; the caption goes above or below; caption "" = no caption
  ("raw", text)               written as is (used for an algorithm block that is not a table)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

OUT = Path(__file__).parent / "smoke_corpus"

BUNDLES = {
    "alpha-signs-dataset": {
        "meta": {
            "title": "AlphaSigns: A Continuous ASL Corpus",
            "authors": ["Ada Alpha", "Bo Beta"],
            "year": "2022",
            "venue": "TestConf 2022",
            "arxiv_id": "2201.00001",
            "doi": "10.0000/alpha.2022",
        },
        "pages": [
            [
                ("h1", "AlphaSigns: A Continuous ASL Corpus"),
                ("h2", "Abstract"),
                (
                    "p",
                    "We present AlphaSigns, a continuous American Sign Language corpus recorded in a studio with a multi-camera setup. The corpus contains 80 hours of video from 11 signers, recorded at 30 frames per second, with an English translation for every sentence.",
                ),
                ("h2", "1 Introduction"),
                (
                    "p",
                    "Sign language translation needs large corpora, but existing datasets are small or lack English translations. AlphaSigns closes this gap with studio quality video and professional interpreters who sign the English prompts.",
                ),
            ],
            [
                ("h2", "3 Dataset Statistics"),
                (
                    "p",
                    "Table 1 compares AlphaSigns with two existing corpora. AlphaSigns has the longest duration of the studio corpora and a frame rate of 30 for all videos.",
                ),
                (
                    "table",
                    "Table 1. Comparison of continuous ASL corpora.",
                    [
                        ["Dataset", "Hours", "Signers", "Frame rate (fps)"],
                        ["AlphaSigns", "80", "11", "30"],
                        ["OldSigns", "35", "4", "25"],
                        ["WebSigns", "984", "2,000", "24"],
                    ],
                    "above",
                ),
            ],
            [
                ("h2", "4 Annotation"),
                (
                    "p",
                    "Annotations were produced by expert annotators who are fluent in ASL. Inter-annotator agreement on gloss boundaries reached a kappa of 0.91 on a held-out sample of 500 sentences.",
                ),
                ("h2", "References"),
                (
                    "p",
                    "[1] Someone Else. A paper about sign language corpora. In Proceedings of TestConf, 2020. Pages 1 to 10.",
                ),
            ],
        ],
    },
    "beta-avatar-study": {
        "meta": {
            "title": "Evaluating Signing Avatars with Deaf Participants",
            "authors": ["Cy Gamma"],
            "year": "2024",
            "venue": "AvatarConf 2024",
            "arxiv_id": "2402.00002",
            "doi": "",
        },
        "pages": [
            [
                ("h1", "Evaluating Signing Avatars with Deaf Participants"),
                ("h2", "Abstract"),
                (
                    "p",
                    "We report a user study with 24 Deaf participants who rated how well they understood a signing avatar and a human signer on a 5-point scale. Participants rated the avatar 3.4 and the human signer 4.6 on average.",
                ),
                ("h2", "1 Introduction"),
                (
                    "p",
                    "Signing avatars promise on-demand sign language content, but few studies measure whether Deaf users understand them. Our study compares one avatar with recorded human video.",
                ),
            ],
            [
                ("h2", "3 Results"),
                (
                    "p",
                    "Comprehension scores are listed in Table 2. Participants understood the human video better than the avatar in every question block.",
                ),
                (
                    "table",
                    "Table 2. Comprehension scores by condition (1 = not understood, 5 = fully understood).",
                    [
                        ["Condition", "Participants", "Comprehension (1-5)"],
                        ["Human video", "24", "4.6"],
                        ["Avatar", "24", "3.4"],
                    ],
                    "below",
                ),
            ],
            [
                ("h2", "4 Discussion"),
                (
                    "p",
                    "Participants said that the avatar face was hard to read and that facial expressions that mark questions were missing. The study used a seated avatar with a fixed camera and did not vary body posture.",
                ),
            ],
        ],
    },
    "gamma-hand-model": {
        "meta": {
            "title": "GammaHand: Hand Pose Recovery from Video",
            "authors": ["Di Delta"],
            "year": "2023",
            "venue": "VisionConf 2023",
            "arxiv_id": "",
            "doi": "",
        },
        "pages": [
            [
                ("h1", "GammaHand: Hand Pose Recovery from Video"),
                ("h2", "Abstract"),
                (
                    "p",
                    "GammaHand recovers three-dimensional hand pose from a single image and runs at 24 frames per second on an NVIDIA GPU. It reduces the mean joint error by 12 percent against the previous method.",
                ),
                ("h2", "3 Method"),
                (
                    "p",
                    "The method estimates the hand pose for each frame and refines it over time. Algorithm 1 shows the procedure.",
                ),
                (
                    "raw",
                    "| for each frame t do\n|   estimate hand pose p_t\n|   refine p_t with temporal filter\n| end for",
                ),
            ],
            [
                ("h2", "4 Results"),
                (
                    "p",
                    "We evaluate on a public benchmark. The mean joint error in millimetres and the frame rate are listed below.",
                ),
                (
                    "table",
                    "",
                    [["Method", "Error (mm)", "FPS"], ["Previous", "9.1", "10"], ["GammaHand", "8.0", "24"]],
                    "none",
                ),
            ],
        ],
    },
}


def _render(spec: dict) -> tuple[str, list[str], list[dict]]:
    md_lines: list[str] = []
    pages: list[str] = []
    toc: list[dict] = []
    for page_id, blocks in enumerate(spec["pages"]):
        page_lines: list[str] = []
        for block in blocks:
            kind = block[0]
            if kind in ("h1", "h2"):
                md_lines += [("# " if kind == "h1" else "## ") + block[1], ""]
                page_lines += [block[1], ""]
                toc.append({"title": block[1], "heading_level": 1 if kind == "h1" else 2, "page_id": page_id})
            elif kind == "p":
                md_lines += [block[1], ""]
                page_lines += [block[1], ""]
            elif kind == "raw":
                md_lines += [block[1], ""]
                page_lines += [re.sub(r"^\|\s*", "", line) for line in block[1].splitlines()] + [""]
            elif kind == "table":
                _, caption, rows, side = block
                table = ["| " + " | ".join(rows[0]) + " |", "|" + "|".join("---" for _ in rows[0]) + "|"]
                table += ["| " + " | ".join(r) + " |" for r in rows[1:]]
                if caption and side == "above":
                    md_lines += [caption, ""]
                md_lines += [*table, ""]
                if caption and side == "below":
                    md_lines += [caption, ""]
                if caption:
                    page_lines += [caption]
                page_lines += [" ".join(r) for r in rows] + [""]
        pages.append("\n".join(page_lines))
    return "\n".join(md_lines).rstrip() + "\n", pages, toc


def main() -> None:
    for name, spec in BUNDLES.items():
        folder = OUT / name
        meta_dir = folder / "assets" / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        markdown, pages, toc = _render(spec)
        (folder / f"{name}.md").write_text(markdown)
        (folder / "manifest.json").write_text(
            json.dumps({"schema_version": "paper2assets.v1", "layout": "v2-assets"}, indent=2) + "\n"
        )
        (meta_dir / "metadata.json").write_text(json.dumps(spec["meta"], indent=2) + "\n")
        (meta_dir / "text.txt").write_text("\f".join(pages))
        (meta_dir / "marker_meta.json").write_text(json.dumps({"table_of_contents": toc}, indent=2) + "\n")
        print(name, len(pages), "pages")


if __name__ == "__main__":
    main()
