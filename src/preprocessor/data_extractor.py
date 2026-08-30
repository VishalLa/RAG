#!/usr/bin/env python3
from __future__ import annotations

import os
import io
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image

os.environ.setdefault("FLAGS_use_onednn", "0")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")

try:
    import pymupdf as fitz
except Exception:
    import fitz

try:
    from paddleocr import PaddleOCR
except Exception as exc:
    PaddleOCR = None
    PADDLEOCR_IMPORT_ERROR = exc
else:
    PADDLEOCR_IMPORT_ERROR = None


class Pdf_To_Json:
    """Extract positioned PDF text and OCR fallback data into structured JSON.

    Selectable PDF text is processed directly. PaddleOCR is initialized lazily
    only for pages that do not contain selectable text.
    """

    _ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
    _WHITESPACE_RE = re.compile(r"\s+")

    HEADING_MAX_WORDS = 10
    HEADING_MAX_CHARS = 90
    HEADING_SIZE_RATIO = 1.12
    BOLD_FLAG_BIT = 1 << 4

    _CODE_LIKE_RE = re.compile(r"[:=(){}\[\]<>]|:-|\.\s*$")

    TABLE_COLUMN_GAP_PT = 24.0
    COLUMN_GUTTER_MIN_WIDTH_RATIO = 0.02
    SAME_LINE_MAX_HGAP_PT = 50.0
    COLUMN_DETECTION_BANDS = 12
    MIN_NARROW_BLOCKS_PER_BAND = 3
    COLUMN_MIDPOINT_AGREEMENT_RATIO = 0.05
    COLUMN_AGREEMENT_MIN_FRACTION = 0.5

    def __init__(self, ln: str = "en") -> None:
        self.ocr = None
        self._ocr_lang = ln

    def _get_ocr(self) -> "PaddleOCR": # type: ignore
        """Create and cache a PaddleOCR engine for image-only PDF pages.

        Returns:
            PaddleOCR: Cached OCR engine instance.

        Raises:
            RuntimeError: If PaddleOCR is unavailable or cannot be configured.
        """
        if self.ocr is not None:
            return self.ocr

        if PaddleOCR is None:
            raise RuntimeError(
                "PaddleOCR is not installed. Run: pip install paddleocr pymupdf pillow numpy"
            ) from PADDLEOCR_IMPORT_ERROR

        candidates = [
            {"use_textline_orientation": True, "enable_mkldnn": False, "lang": self._ocr_lang},
            {"use_textline_orientation": True, "lang": self._ocr_lang},
            {"use_angle_cls": True, "lang": self._ocr_lang},
            {"lang": self._ocr_lang},
        ]

        last_exc: Optional[Exception] = None
        for kwargs in candidates:
            try:
                self.ocr = PaddleOCR(**kwargs)
                return self.ocr
            except (TypeError, ValueError) as exc:
                last_exc = exc
                continue

        raise RuntimeError(
            f"Could not initialize PaddleOCR with any candidate kwargs: {last_exc}"
        )


    @staticmethod
    def build_default_json(title: str) -> Dict[str, Any]:
        """Create the root JSON structure for one scanned document.

        Args:
            title: Document filename or title stored in the root object.

        Returns:
            Dict[str, Any]: Object containing ``title`` and an empty ``content`` map.
        """
        return {
            "title": title,
            "content": {}
        }


    def _clean_text(
        self,
        text: str
    ) -> str:
        """Remove zero-width characters and normalize whitespace.

        Args:
            text: Raw text extracted from PDF spans or OCR.

        Returns:
            str: Cleaned text with surrounding whitespace removed.
        """
        if not text:
            return ""
        text = self._ZERO_WIDTH_RE.sub("", text)
        text = self._WHITESPACE_RE.sub(" ", text)
        return text.strip()


    def _is_likely_heading(
        self,
        text: str,
        font_size: float,
        is_bold: bool,
        body_font_size: float,
        body_is_bold_dominant: bool,
    ) -> bool:
        """Classify a short, larger, or newly bold line as a heading.

        Args:
            text: Candidate line text.
            font_size: Candidate line font size.
            is_bold: Whether the candidate uses a bold font.
            body_font_size: Most common body font size on the page.
            body_is_bold_dominant: Whether bold is dominant in page text.

        Returns:
            bool: True when the line matches the heading heuristics.
        """
        if not text:
            return False

        cleaned = text.strip()
        if len(cleaned) < 3 or len(cleaned) > self.HEADING_MAX_CHARS:
            return False

        word_count = len(cleaned.split())
        if word_count == 0 or word_count > self.HEADING_MAX_WORDS:
            return False

        if self._CODE_LIKE_RE.search(cleaned):
            return False

        larger_font = (
            body_font_size > 0
            and font_size >= body_font_size * self.HEADING_SIZE_RATIO
        )
        newly_bold = is_bold and not body_is_bold_dominant

        return larger_font or newly_bold


    def _find_local_gutter_midpoint(
        self,
        blocks: List[Dict[str, Any]],
        page_width: float,
    ) -> Optional[float]:
        """Find a single candidate column-gutter midpoint from a set of
        blocks that are assumed to share a common vertical extent (a
        "band"). Returns None if no sufficiently wide gutter is found.

        This is the same histogram/zero-run search used previously, but
        scoped to whatever ``blocks`` are passed in rather than the whole
        page, so callers can restrict it to one horizontal band at a time.
        """
        if len(blocks) < self.MIN_NARROW_BLOCKS_PER_BAND or page_width <= 0:
            return None

        bins = 200
        coverage = np.zeros(bins)
        bin_w = page_width / bins
        for b in blocks:
            x0, x1 = b["bbox"][0], b["bbox"][2]
            i0 = max(0, min(bins - 1, int(x0 / bin_w)))
            i1 = max(0, min(bins - 1, int(x1 / bin_w)))
            coverage[i0:i1 + 1] += 1

        lo, hi = int(bins * 0.15), int(bins * 0.85)
        zero_runs: List[Tuple[int, int]] = []
        run_start: Optional[int] = None
        for i in range(lo, hi):
            if coverage[i] == 0:
                if run_start is None:
                    run_start = i
            else:
                if run_start is not None:
                    zero_runs.append((run_start, i))
                    run_start = None
        if run_start is not None:
            zero_runs.append((run_start, hi))

        if not zero_runs:
            return None

        best = max(zero_runs, key=lambda r: r[1] - r[0])
        gutter_x0 = best[0] * bin_w
        gutter_x1 = best[1] * bin_w
        gutter_width = gutter_x1 - gutter_x0

        if gutter_width < page_width * self.COLUMN_GUTTER_MIN_WIDTH_RATIO:
            return None

        return (gutter_x0 + gutter_x1) / 2.0


    def _detect_columns(
        self,
        blocks: List[Dict[str, Any]],
        page_width: float,
        page_height: Optional[float] = None,
    ) -> List[Tuple[float, float]]:
        """Detect vertical column bands for a page from text block x-ranges.

        Args:
            blocks: Positioned text blocks for the page (pre-line-grouping).
            page_width: Width of the page in points.
            page_height: Height of the page in points. If omitted, it is
                inferred from the maximum block bottom coordinate.

        Returns:
            List[Tuple[float, float]]: Column bands as (x0, x1) tuples,
                sorted left-to-right. A single-column (or undetectable)
                page returns one band spanning the full page width.

        The page is sliced into horizontal bands, and a candidate gutter
        midpoint is searched for independently within each band. A page
        is only treated as 2-column if a majority of bands that produced
        a candidate agree on roughly the same midpoint (see
        ``COLUMN_AGREEMENT_MIN_FRACTION``). This makes detection robust
        to a single anomalous region on the page - e.g. a 3-column
        author block sitting above 2-column body text - which would
        otherwise contaminate a single whole-page gutter search: a block
        crossing the true body-text gutter at one y-position would erase
        that gutter from a page-wide histogram even though the gutter is
        real and consistent everywhere else on the page.
        """
        if not blocks or page_width <= 0:
            return [(0.0, page_width)]

        narrow = [
            b for b in blocks
            if (b["bbox"][2] - b["bbox"][0]) < page_width * 0.6
        ]
        if len(narrow) < 6:
            return [(0.0, page_width)]

        if page_height is None:
            page_height = max(b["bbox"][3] for b in narrow)
        if page_height <= 0:
            return [(0.0, page_width)]

        band_height = page_height / self.COLUMN_DETECTION_BANDS
        bands: List[List[Dict[str, Any]]] = [[] for _ in range(self.COLUMN_DETECTION_BANDS)]
        for b in narrow:
            center_y = b.get("center_y", (b["bbox"][1] + b["bbox"][3]) / 2.0)
            band_index = min(
                self.COLUMN_DETECTION_BANDS - 1,
                max(0, int(center_y / band_height)),
            )
            bands[band_index].append(b)

        candidate_midpoints: List[float] = []
        for band_blocks in bands:
            midpoint = self._find_local_gutter_midpoint(band_blocks, page_width)
            if midpoint is not None:
                candidate_midpoints.append(midpoint)

        if not candidate_midpoints:
            return [(0.0, page_width)]

        candidate_midpoints.sort()
        consensus = candidate_midpoints[len(candidate_midpoints) // 2]

        tolerance = page_width * self.COLUMN_MIDPOINT_AGREEMENT_RATIO
        agreeing = [m for m in candidate_midpoints if abs(m - consensus) <= tolerance]

        min_agreeing = max(1, int(round(
            self.COLUMN_AGREEMENT_MIN_FRACTION * len(candidate_midpoints)
        )))
        if len(agreeing) < min_agreeing:
            return [(0.0, page_width)]

        final_midpoint = float(np.mean(agreeing))
        return [(0.0, final_midpoint), (final_midpoint, page_width)]


    def _assign_columns(
        self,
        blocks: List[Dict[str, Any]],
        columns: List[Tuple[float, float]],
    ) -> Tuple[List[List[Dict[str, Any]]], List[Dict[str, Any]]]:
        """Split blocks into per-column lists plus a full-width spanning list.

        Args:
            blocks: Positioned text blocks for the page.
            columns: Column bands from ``_detect_columns``.

        Returns:
            Tuple[List[List[Dict[str, Any]]], List[Dict[str, Any]]]:
                Per-column block lists (same order as ``columns``), and a
                separate list of blocks that substantially overlap more
                than one column band (titles, headers, wide tables/figures,
                and - importantly - any block from an anomalous region
                like a 3-column author row that spans across the 2-column
                midpoint chosen for the page as a whole).
        """
        if len(columns) <= 1:
            return [list(blocks)], []

        column_blocks: List[List[Dict[str, Any]]] = [[] for _ in columns]
        spanning: List[Dict[str, Any]] = []

        for b in blocks:
            x0, x1 = b["bbox"][0], b["bbox"][2]
            overlaps = []
            for idx, (cx0, cx1) in enumerate(columns):
                overlap = min(x1, cx1) - max(x0, cx0)
                if overlap > 0:
                    overlaps.append((idx, overlap))

            if len(overlaps) >= 2:
                spanning.append(b)
            elif overlaps:
                column_blocks[overlaps[0][0]].append(b)
            else:
                centers = [
                    (idx, abs((x0 + x1) / 2 - (cx0 + cx1) / 2))
                    for idx, (cx0, cx1) in enumerate(columns)
                ]
                best_idx = min(centers, key=lambda t: t[1])[0]
                column_blocks[best_idx].append(b)

        return column_blocks, spanning


    def _ordered_blocks_for_page(
        self,
        blocks: List[Dict[str, Any]],
        page_width: float,
        page_height: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Reorder page blocks into correct human reading order.

        Args:
            blocks: Positioned text blocks for the page, in arbitrary order.
            page_width: Width of the page in points.
            page_height: Height of the page in points (see
                ``_detect_columns``).

        Returns:
            List[Dict[str, Any]]: Blocks ordered so that, for multi-column
                pages, spanning blocks above both columns come first, then
                each column is read top-to-bottom in turn (left before
                right), then trailing spanning blocks come last. Single-
                column pages are simply returned in top-to-bottom order.

        Note: a region that is genuinely a different column count than
        the rest of the page (e.g. a 3-column author block on an
        otherwise 2-column page) will have its blocks classified as
        "spanning" if they cross the page's chosen 2-column midpoint,
        and so will be read left-to-right in that region's own natural
        order rather than being forced into the 2-column split - it just
        won't be re-split into 3 columns internally. Getting a fully
        correct reading order for regions with a *third*, different
        column count is a further limitation beyond this fix's scope;
        what this fix guarantees is that such a region no longer
        corrupts the gutter used for the rest of the (dominant, 2-column)
        page content.
        """
        columns = self._detect_columns(blocks, page_width, page_height)
        column_blocks, spanning = self._assign_columns(blocks, columns)

        for col in column_blocks:
            col.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
        spanning.sort(key=lambda b: b["bbox"][1])

        if len(columns) <= 1:
            combined = (column_blocks[0] if column_blocks else []) + spanning
            combined.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
            return combined

        col_start_y = min(
            (c[0]["bbox"][1] for c in column_blocks if c), default=float("inf")
        )
        col_end_y = max(
            (c[-1]["bbox"][1] for c in column_blocks if c), default=float("-inf")
        )

        before = [b for b in spanning if b["bbox"][1] <= col_start_y]
        after = [b for b in spanning if b["bbox"][1] >= col_end_y]
        middle = [b for b in spanning if b not in before and b not in after]

        ordered: List[Dict[str, Any]] = []
        ordered.extend(before)

        first_col = True
        for col in column_blocks:
            if first_col and middle:
                merged: List[Dict[str, Any]] = []
                mi = 0
                for item in col:
                    while mi < len(middle) and middle[mi]["bbox"][1] < item["bbox"][1]:
                        merged.append(middle[mi])
                        mi += 1
                    merged.append(item)
                merged.extend(middle[mi:])
                ordered.extend(merged)
            else:
                ordered.extend(col)
            first_col = False

        ordered.extend(after)
        return ordered


    def _group_line_by_y(
        self,
        lines: List[Dict[str, Any]],
        threshold: float = 6.0
    ) -> List[List[Dict[str, Any]]]:
        """Group positioned text items that belong to the same visual line.

        Args:
            lines: Positioned text items containing ``center_y`` and ``bbox``,
                already in the desired reading order (see
                ``_ordered_blocks_for_page``). This method preserves that
                order and only merges *consecutive* items into a line.
            threshold: Maximum vertical-center distance for one visual line.

        Returns:
            List[List[Dict[str, Any]]]: Groups of items belonging to each line.

        Only consecutive items are merged, and only when they are also
        horizontally close (``SAME_LINE_MAX_HGAP_PT``). This prevents two
        different-column lines that happen to sit at the same page height
        from being fused into one "line" with column-splitting logic later
        misreading them as table cells.
        """
        if not lines:
            return []

        groups: List[List[Dict[str, Any]]] = [[lines[0]]]
        for line in lines[1:]:
            last_group = groups[-1]
            group_y = float(np.mean([it["center_y"] for it in last_group]))
            last_item = last_group[-1]
            horizontal_gap = line["bbox"][0] - last_item["bbox"][2]

            same_line = (
                abs(line["center_y"] - group_y) <= threshold
                and horizontal_gap < self.SAME_LINE_MAX_HGAP_PT
            )
            if same_line:
                last_group.append(line)
            else:
                groups.append([line])

        return groups



    def _split_into_columns(
        self,
        items_sorted: List[Dict[str, Any]],
        gap_threshold: float = TABLE_COLUMN_GAP_PT,
    ) -> List[str]:
        """Split same-line text into columns when horizontal gaps are large.

        Args:
            items_sorted: Text items ordered from left to right.
            gap_threshold: Horizontal gap that starts a new column.

        Returns:
            List[str]: Cleaned column values in left-to-right order.
        """
        columns: List[str] = []
        current_parts: List[str] = []
        prev_x1: Optional[float] = None

        for item in items_sorted:
            text = self._clean_text(str(item.get("text", "")))
            if not text:
                continue

            x0 = item["bbox"][0]
            if prev_x1 is not None and (x0 - prev_x1) > gap_threshold:
                if current_parts:
                    columns.append(" ".join(current_parts).strip())
                current_parts = [text]
            else:
                current_parts.append(text)
            prev_x1 = item["bbox"][2]

        if current_parts:
            columns.append(" ".join(current_parts).strip())

        return [c for c in columns if c]


    def _merge_text_groups(
        self,
        groups: List[List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        """Merge same-line items while retaining layout and font metadata.

        Args:
            groups: Visual-line groups returned by ``_group_line_by_y``.

        Returns:
            List[Dict[str, Any]]: One normalized line record per visual line.
        """
        merged: List[Dict[str, Any]] = []

        for group in groups:
            group_sorted = sorted(group, key=lambda it: it["bbox"][0])

            columns = self._split_into_columns(group_sorted)
            if not columns:
                continue

            text_value = self._clean_text(" ".join(columns))
            if not text_value:
                continue

            heights = [it.get("height", 0.0) for it in group_sorted]
            font_sizes = [it.get("font_size", 0.0) for it in group_sorted if it.get("font_size")]
            bold_flags = [it.get("is_bold", False) for it in group_sorted]

            merged.append({
                "text": text_value,
                "columns": columns,
                "col_count": len(columns),
                "height": float(np.mean(heights)) if heights else 0.0,
                "font_size": float(max(font_sizes)) if font_sizes else 0.0,
                "is_bold": any(bold_flags),
                "bbox": [
                    min(item["bbox"][0] for item in group_sorted),
                    min(item["bbox"][1] for item in group_sorted),
                    max(item["bbox"][2] for item in group_sorted),
                    max(item["bbox"][3] for item in group_sorted),
                ],
            })

        return merged


    def _merge_paragraph_lines(
        self,
        lines: List[Dict[str, Any]],
    ) -> List[str]:
        """Combine nearby lines and preserve each source line with ``\\n``.

        Args:
            lines: Normalized visual lines with ``text``, ``bbox``, and ``height``,
                already in reading order (do not re-sort by raw y here, since
                that would undo column-aware ordering for multi-column pages).

        Returns:
            List[str]: Paragraph texts. Each item is one paragraph, and each
                original source line inside it is separated by ``\\n``.

        A larger vertical gap, a change of column, or a "reading order
        backtrack" (next line's top is above the previous line's bottom,
        i.e. we've jumped from the bottom of one column to the top of the
        next) starts a new paragraph.
        """
        if not lines:
            return []

        ordered = list(lines)
        heights = [float(item.get("height", 0.0)) for item in ordered if item.get("height")]
        typical_height = float(np.median(heights)) if heights else 10.0
        paragraph_gap = max(typical_height * 1.8, 8.0)
        paragraphs: List[List[Dict[str, Any]]] = [[ordered[0]]]

        for line in ordered[1:]:
            previous = paragraphs[-1][-1]
            vertical_gap = float(line["bbox"][1]) - float(previous["bbox"][3])
            previous_x0, previous_x1 = previous["bbox"][0], previous["bbox"][2]
            current_x0, current_x1 = line["bbox"][0], line["bbox"][2]
            horizontal_overlap = min(previous_x1, current_x1) - max(previous_x0, current_x0)
            same_column = horizontal_overlap > 0 or abs(current_x0 - previous_x0) <= typical_height * 2

            reading_order_jump = vertical_gap < -typical_height

            if vertical_gap <= paragraph_gap and same_column and not reading_order_jump:
                paragraphs[-1].append(line)
            else:
                paragraphs.append([line])

        values: List[str] = []
        for paragraph in paragraphs:
            texts = [line["text"].strip() for line in paragraph if line.get("text", "").strip()]
            if not texts:
                continue
            values.append("\n".join(texts))

        return values



    def _ocr_to_blocks(
        self,
        ocr_result: Any
    ) -> List[Dict[str, Any]]:
        """Convert legacy or PaddleOCR 3 results into positioned text blocks.

        Args:
            ocr_result: Legacy nested OCR output or a PaddleOCR 3 result object.

        Returns:
            List[Dict[str, Any]]: Normalized text blocks with text, box, and score.
        """
        blocks: List[Dict[str, Any]] = []
        if not ocr_result:
            return blocks

        if hasattr(ocr_result, "get"):
            texts = ocr_result.get("rec_texts", [])
            scores = ocr_result.get("rec_scores", [])
            boxes = ocr_result.get("rec_boxes", ocr_result.get("rec_polys", []))

            for index, text_value in enumerate(texts):
                text = self._clean_text(str(text_value))
                if not text or index >= len(boxes):
                    continue

                box = np.asarray(boxes[index]).tolist()
                if len(box) == 4 and not isinstance(box[0], (list, tuple)):
                    x1, y1, x2, y2 = box
                    bbox = [x1, y1, x2, y2]
                else:
                    x_coords = [point[0] for point in box]
                    y_coords = [point[1] for point in box]
                    bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]

                confidence = float(scores[index]) if index < len(scores) else 0.0

                blocks.append({
                    "text": text,
                    "bbox": bbox,
                    "center_y": (bbox[1] + bbox[3]) / 2.0,
                    "height": max(1.0, bbox[3] - bbox[1]),
                    "font_size": max(1.0, bbox[3] - bbox[1]),
                    "is_bold": False,
                    "confidence": confidence,
                })

            return blocks

        for item in ocr_result:
            if len(item) < 2:
                continue

            box, text_info = item[0], item[1]
            if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                text = self._clean_text(str(text_info[0]))
                conf = float(text_info[1]) if isinstance(text_info[1], (int, float)) else 0.0
            else:
                text = self._clean_text(str(text_info))
                conf = 0.0

            if not text:
                continue

            x_coords = [pt[0] for pt in box]
            y_coords = [pt[1] for pt in box]
            bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
            blocks.append({
                "text": text,
                "bbox": bbox,
                "center_y": (bbox[1] + bbox[3]) / 2.0,
                "height": max(1.0, bbox[3] - bbox[1]),
                "font_size": max(1.0, bbox[3] - bbox[1]),
                "is_bold": False,
                "confidence": conf,
            })

        return blocks


    def _detect_table_rows(
        self,
        lines: List[Dict[str, Any]],
        min_rows: int = 3,
        min_columns: int = 2,
    ) -> Tuple[List[List[str]], Set[int]]:
        """Detect repeated multi-column lines as table rows.

        Args:
            lines: Normalized lines containing a ``columns`` list.
            min_rows: Minimum repeated rows required to call a table.
            min_columns: Minimum columns required in each candidate row.

        Returns:
            Tuple[List[List[str]], Set[int]]: Table rows and indexes consumed
                from paragraph output.
        """
        candidates = [
            (i, ln) for i, ln in enumerate(lines)
            if len(ln.get("columns", [])) >= min_columns
        ]
        if len(candidates) < min_rows:
            return [], set()

        col_counts = Counter(len(ln["columns"]) for _, ln in candidates)
        dominant_count, freq = col_counts.most_common(1)[0]
        if freq < min_rows:
            return [], set()

        rows: List[List[str]] = []
        consumed: Set[int] = set()
        for i, ln in candidates:
            if len(ln["columns"]) == dominant_count:
                rows.append(ln["columns"])
                consumed.add(i)

        if len(rows) < min_rows:
            return [], set()

        return rows, consumed


    def _page_has_table_structure(
        self,
        page: Any,
    ) -> bool:
        """Return whether a page contains visible table-like line geometry.

        Args:
            page: Open PyMuPDF page object.

        Returns:
            bool: True when the page has repeated horizontal or rectangular
                drawing lines that can support table extraction.
        """
        horizontal_lines = 0
        vertical_lines = 0
        rectangles = 0

        for drawing in page.get_drawings():
            for item in drawing.get("items", []):
                if not item:
                    continue
                shape = item[0]
                if shape == "re":
                    rectangles += 1
                elif shape == "l" and len(item) >= 3:
                    start, end = item[1], item[2]
                    if abs(start.y - end.y) <= 1.5:
                        horizontal_lines += 1
                    elif abs(start.x - end.x) <= 1.5:
                        vertical_lines += 1

        return rectangles > 0 or (horizontal_lines >= 3 and vertical_lines >= 2)


    def _extract_image_pixels(
        self,
        image_bytes: bytes,
        max_side: int = 32
    ) -> List[List[int]]:
        """Return sampled RGB pixels from an embedded image.

        Args:
            image_bytes: Encoded image bytes extracted from the PDF.
            max_side: Maximum output width or height after resizing.

        Returns:
            List[List[int]]: Flattened RGB pixel triples, or an empty list when
                the image cannot be decoded.
        """
        try:
            pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            rgb = np.asarray(pil_image)
        except Exception:
            return []

        if rgb.size == 0:
            return []

        height, width = rgb.shape[:2]
        scale = min(max_side / max(height, width), 1.0)
        new_height = max(1, int(height * scale))
        new_width = max(1, int(width * scale))
        resized = np.asarray(
            Image.fromarray(rgb).resize(
                (new_width, new_height),
                Image.Resampling.BILINEAR
            )
        )
        return resized.reshape(-1, 3).tolist()



    def _extract_pdf_images(
        self,
        pdf_path: str
    ) -> List[Dict[str, Any]]:
        """Extract embedded PDF images and their page and name metadata.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            List[Dict[str, Any]]: Image records containing page, dimensions, and
                a generated image name. Pixel arrays are intentionally omitted.
        """
        doc = fitz.open(pdf_path)
        images: List[Dict[str, Any]] = []

        for page_number, page in enumerate(doc, start=1):
            for img_index, img in enumerate(page.get_images(full=True), start=1):
                xref = img[0]
                image_data = doc.extract_image(xref)
                if not image_data:
                    continue

                image_bytes = image_data.get("image")
                if not image_bytes:
                    continue

                try:
                    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                    width, height = pil_image.size
                except Exception:
                    width, height = 0, 0

                images.append({
                    "page": page_number,
                    "image_index": img_index,
                    "name": f"page_{page_number}_image_{img_index}.{image_data.get('ext', 'bin')}",
                    "width": width,
                    "height": height,
                })

        return images


    def _pdf_text_to_blocks(
        self,
        page: Any
    ) -> List[Dict[str, Any]]:
        """Read selectable PDF text spans with position and font metadata.

        Args:
            page: Open PyMuPDF page object.

        Returns:
            List[Dict[str, Any]]: Positioned text blocks with font information.
        """
        blocks: List[Dict[str, Any]] = []

        page_dict = page.get_text("dict")
        for block in page_dict.get("blocks", []):
            if block.get("type", 0) != 0:  # 0 = text block, 1 = image block
                continue

            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue

                text_parts = [s.get("text", "") for s in spans]
                line_text = self._clean_text("".join(text_parts))
                if not line_text:
                    continue

                x0 = min(s["bbox"][0] for s in spans)
                y0 = min(s["bbox"][1] for s in spans)
                x1 = max(s["bbox"][2] for s in spans)
                y1 = max(s["bbox"][3] for s in spans)

                dominant_span = max(spans, key=lambda s: s.get("size", 0.0))
                font_size = float(dominant_span.get("size", 0.0))
                flags = int(dominant_span.get("flags", 0))
                is_bold = bool(flags & self.BOLD_FLAG_BIT) or "bold" in str(
                    dominant_span.get("font", "")
                ).lower()

                blocks.append({
                    "text": line_text,
                    "bbox": [x0, y0, x1, y1],
                    "center_y": (y0 + y1) / 2.0,
                    "height": max(1.0, y1 - y0),
                    "font_size": font_size,
                    "is_bold": is_bold,
                    "confidence": 1.0,
                })

        return blocks


    def scan_pdf(
        self,
        pdf_path: str
    ) -> Dict[str, Any]:
        """Extract a PDF into sections containing headings, paragraphs, tables, and images.

        Args:
            pdf_path: Path to the PDF file to scan.

        Returns:
            Dict[str, Any]: JSON-serializable document structure with ``title``
                and ordered content sections.

        Raises:
            FileNotFoundError: If ``pdf_path`` does not exist.

        Selectable text is preferred for speed and accuracy. Pages without
        selectable text are rendered and processed with PaddleOCR. Pages are
        first reordered into column-aware reading order (see
        ``_ordered_blocks_for_page``) so multi-column layouts are read left
        column top-to-bottom, then right column top-to-bottom, instead of
        interleaving both columns by raw y-position. Column detection is
        banded by vertical position so an anomalous region (e.g. a
        3-column author block above 2-column body text) can't corrupt the
        gutter detected for the rest of the page. Paragraph lines are
        grouped by layout and retain ``\\n`` between source lines.
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        doc = fitz.open(pdf_path)
        result = self.build_default_json(os.path.basename(pdf_path))
        content_map: Dict[str, Any] = result["content"]
        section_counter = 0
        current_section: Optional[Dict[str, Any]] = None
        section_buffer: List[Dict[str, Any]] = []

        def start_new_section(title: str, page_number: int) -> Dict[str, Any]:
            nonlocal section_counter
            section_counter += 1
            key = f"section_{section_counter}"
            payload = {
                "title": title,
                "page": page_number,
                "paragraphs": {},
                "tables": [],
                "images": [],
            }
            content_map[key] = payload
            return payload

        def flush_section() -> None:
            """Finalize the currently-open section: run table detection
            scoped ONLY to this section's own lines (never a whole page),
            then emit whatever's left as ordered paragraphs."""
            nonlocal section_buffer
            if current_section is not None and section_buffer:
                table_lines = [
                    line for line in section_buffer
                    if line.get("has_table_structure", False)
                ]
                table_rows, consumed_lines = self._detect_table_rows(table_lines)
                consumed = {
                    index for index, line in enumerate(section_buffer)
                    if id(line) in {
                        id(table_lines[row_index]) for row_index in consumed_lines
                    }
                }
                if table_rows:
                    current_section["tables"].extend(table_rows)

                paragraph_lines = [
                    line for index, line in enumerate(section_buffer)
                    if index not in consumed
                ]
                paragraphs = self._merge_paragraph_lines(paragraph_lines)
                for para_index, text in enumerate(paragraphs, start=1):
                    current_section["paragraphs"][f"para{para_index}"] = text

            section_buffer = []

        for page_number, page in enumerate(doc, start=1):
            page_has_table_structure = self._page_has_table_structure(page)
            blocks = self._pdf_text_to_blocks(page=page)

            if not blocks:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                page_image = np.asarray(image)

                ocr = self._get_ocr()
                try:
                    ocr_result = ocr.predict(page_image)
                except TypeError:
                    ocr_result = ocr.ocr(page_image)

                first_result = (
                    ocr_result[0]
                    if isinstance(ocr_result, list) and len(ocr_result) > 0
                    else ocr_result
                )
                blocks = self._ocr_to_blocks(first_result)

            if not blocks:
                continue

            page_width = float(page.rect.width)
            page_height = float(page.rect.height)
            ordered_blocks = self._ordered_blocks_for_page(blocks, page_width, page_height)

            line_groups = self._group_line_by_y(ordered_blocks, threshold=6.0)
            merged_lines = self._merge_text_groups(line_groups)
            if not merged_lines:
                continue

            size_counter = Counter(
                round(ln["font_size"], 1) for ln in merged_lines if ln["font_size"] > 0
            )
            body_font_size = size_counter.most_common(1)[0][0] if size_counter else 0.0

            bold_counter = Counter(ln["is_bold"] for ln in merged_lines)
            body_is_bold_dominant = bold_counter.most_common(1)[0][0] if bold_counter else False

            for ln in merged_lines:
                ln["has_table_structure"] = page_has_table_structure
                text = ln["text"].strip()
                if not text:
                    continue

                if self._is_likely_heading(
                    text, ln["font_size"], ln["is_bold"],
                    body_font_size, body_is_bold_dominant,
                ):
                    if current_section is not None and not section_buffer:
                        current_section["title"] = (
                            f"{current_section['title']} {text}".strip()
                        )
                        continue
                    flush_section()
                    current_section = start_new_section(text, page_number)
                    continue

                if current_section is None:
                    current_section = start_new_section(f"Page {page_number}", page_number)

                section_buffer.append(ln)

        flush_section()  # close out whatever section was open at document end

        images = self._extract_pdf_images(pdf_path)
        if images:
            content_map["images"] = {
                "title": "Images",
                "paragraphs": {},
                "tables": [],
                "images": images,
            }

        return result
