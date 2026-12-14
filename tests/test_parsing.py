"""Unit tests for structured receipt parsing, Qwen LLM adapter, and KORIE IE evaluation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from src.parsing import (
    DEFAULT_QWEN_MODEL_ID,
    ParsedReceipt,
    QwenReceiptParser,
    ReceiptItem,
    ReceiptParser,
    RuleBasedReceiptParser,
    build_extraction_prompt,
    evaluate_structured_extraction,
    extract_json_from_response,
    load_korie_ie_annotations,
    parse_number,
)


class TestSchemaAndNumbers(unittest.TestCase):
    """Tests for ReceiptItem, ParsedReceipt, and parse_number."""

    def test_parse_number_korean_and_european(self) -> None:
        self.assertEqual(parse_number("1,500"), 1500.0)
        self.assertEqual(parse_number("12,000원"), 12000.0)
        self.assertEqual(parse_number("₩4,500"), 4500.0)
        self.assertEqual(parse_number("2,50"), 2.5)
        self.assertEqual(parse_number("€ 12,90"), 12.9)
        self.assertEqual(parse_number("1.234,50 EUR"), 1234.5)
        self.assertEqual(parse_number("1,234.50"), 1234.5)
        self.assertEqual(parse_number(42), 42.0)
        self.assertIsNone(parse_number(None))
        self.assertIsNone(parse_number(""))
        self.assertIsNone(parse_number("N/A"))
        self.assertIsNone(parse_number(True))

    def test_receipt_item_roundtrip_and_aliases(self) -> None:
        item = ReceiptItem(
            name="아메리카노",
            quantity=2.0,
            unit="잔",
            unit_price=4500.0,
            total_price=9000.0,
        )
        restored = ReceiptItem.from_dict(item.to_dict())
        self.assertEqual(restored, item)

        korie_item = ReceiptItem.from_dict(
            {
                "Description": "삼각김밥",
                "Quantity": "2",
                "Price": "1,500원",
                "TotalPrice": "3,000원",
            }
        )
        self.assertEqual(korie_item.name, "삼각김밥")
        self.assertEqual(korie_item.quantity, 2.0)
        self.assertEqual(korie_item.unit_price, 1500.0)
        self.assertEqual(korie_item.total_price, 3000.0)

    def test_parsed_receipt_roundtrip_and_korie_aliases(self) -> None:
        receipt = ParsedReceipt(
            merchant_name="스타벅스 강남점",
            transaction_date="2024-03-15",
            transaction_time="14:23:10",
            subtotal=12727.0,
            total_tax=1273.0,
            total=14000.0,
            items=[
                ReceiptItem(name="아메리카노", quantity=2.0, unit_price=4500.0, total_price=9000.0),
                ReceiptItem(name="카페라떼", quantity=1.0, unit_price=5000.0, total_price=5000.0),
            ],
            raw_lines=["스타벅스 강남점", "합계 14,000원"],
            parser_name="rule_based",
        )
        as_dict = receipt.to_dict()
        restored = ParsedReceipt.from_dict(as_dict)
        self.assertEqual(restored, receipt)

        korie_receipt = ParsedReceipt.from_dict(
            {
                "MerchantName": "CU 역삼점",
                "TransactionDate": "2024-05-01",
                "TransactionTime": "09:15",
                "Subtotal": "4,545",
                "TotalTax": "455",
                "Total": "5,000",
                "Items": [{"Item": "우유", "Quantity": 1, "TotalPrice": "5,000"}],
            }
        )
        self.assertEqual(korie_receipt.merchant_name, "CU 역삼점")
        self.assertEqual(korie_receipt.total, 5000.0)
        self.assertEqual(len(korie_receipt.items), 1)
        self.assertEqual(korie_receipt.items[0].name, "우유")


class TestRuleBasedReceiptParser(unittest.TestCase):
    """Tests for RuleBasedReceiptParser on Korean and European/English receipts."""

    def setUp(self) -> None:
        self.parser = RuleBasedReceiptParser()

    def test_is_receipt_parser_subclass(self) -> None:
        self.assertIsInstance(self.parser, ReceiptParser)

    def test_korean_receipt_parsing(self) -> None:
        lines = [
            "스타벅스 강남점",
            "사업자번호: 123-45-67890",
            "2024-03-15 14:23:10",
            "--------------------------------",
            "품명           단가   수량    금액",
            "아메리카노(ICE)  4,500   2    9,000",
            "카페라떼        5,000   1    5,000",
            "우유 2개 5,600원",
            "--------------------------------",
            "소계                        17,818원",
            "부가세                       1,782원",
            "합계                        19,600원",
            "신용카드                     19,600",
        ]
        parsed = self.parser.parse(lines)
        self.assertEqual(parsed.parser_name, "rule_based")
        self.assertEqual(parsed.merchant_name, "스타벅스 강남점")
        self.assertEqual(parsed.transaction_date, "2024-03-15")
        self.assertEqual(parsed.transaction_time, "14:23:10")
        self.assertEqual(parsed.subtotal, 17818.0)
        self.assertEqual(parsed.total_tax, 1782.0)
        self.assertEqual(parsed.total, 19600.0)
        self.assertEqual(len(parsed.items), 3)

        self.assertEqual(parsed.items[0].name, "아메리카노(ICE)")
        self.assertEqual(parsed.items[0].quantity, 2.0)
        self.assertEqual(parsed.items[0].unit_price, 4500.0)
        self.assertEqual(parsed.items[0].total_price, 9000.0)

        self.assertEqual(parsed.items[1].name, "카페라떼")
        self.assertEqual(parsed.items[1].quantity, 1.0)
        self.assertEqual(parsed.items[1].total_price, 5000.0)

        self.assertEqual(parsed.items[2].name, "우유")
        self.assertEqual(parsed.items[2].quantity, 2.0)
        self.assertEqual(parsed.items[2].unit, "개")
        self.assertEqual(parsed.items[2].total_price, 5600.0)

    def test_european_spanish_english_receipt_parsing(self) -> None:
        lines = [
            "MERCADONA S.A.",
            "CIF A-46103834",
            "15/03/2024 18:45",
            "2 x Leche Entera 1L    1,90 €",
            "Pan Rustico            1,20 EUR",
            "3x Croissant 0,85      2,55 €",
            "Cafe Latte 2 x 2.50    5.00",
            "SUBTOTAL               9,68 €",
            "IVA 10%                0,97 €",
            "TOTAL                 10,65 €",
            "TARJETA VISA          10,65 €",
        ]
        parsed = self.parser.parse(lines)
        self.assertEqual(parsed.merchant_name, "MERCADONA S.A.")
        self.assertEqual(parsed.transaction_date, "2024-03-15")
        self.assertEqual(parsed.transaction_time, "18:45")
        self.assertAlmostEqual(parsed.subtotal or 0.0, 9.68, places=2)
        self.assertAlmostEqual(parsed.total_tax or 0.0, 0.97, places=2)
        self.assertAlmostEqual(parsed.total or 0.0, 10.65, places=2)
        self.assertEqual(len(parsed.items), 4)

        self.assertEqual(parsed.items[0].name, "Leche Entera 1L")
        self.assertEqual(parsed.items[0].quantity, 2.0)
        self.assertAlmostEqual(parsed.items[0].total_price or 0.0, 1.90, places=2)

        self.assertEqual(parsed.items[1].name, "Pan Rustico")
        self.assertAlmostEqual(parsed.items[1].total_price or 0.0, 1.20, places=2)

        self.assertEqual(parsed.items[2].name, "Croissant")
        self.assertEqual(parsed.items[2].quantity, 3.0)
        self.assertAlmostEqual(parsed.items[2].unit_price or 0.0, 0.85, places=2)
        self.assertAlmostEqual(parsed.items[2].total_price or 0.0, 2.55, places=2)

        self.assertEqual(parsed.items[3].name, "Cafe Latte")
        self.assertEqual(parsed.items[3].quantity, 2.0)
        self.assertAlmostEqual(parsed.items[3].unit_price or 0.0, 2.50, places=2)
        self.assertAlmostEqual(parsed.items[3].total_price or 0.0, 5.00, places=2)

    def test_raw_text_fallback_and_empty_input(self) -> None:
        raw_text = "CAFE BAR\n2024.06.01 08:30\nEspresso 2.50\nTOTAL 2.50"
        parsed = self.parser.parse([], raw_text=raw_text)
        self.assertEqual(parsed.merchant_name, "CAFE BAR")
        self.assertEqual(parsed.total, 2.5)
        self.assertEqual(len(parsed.items), 1)

        empty = self.parser.parse([])
        self.assertIsNone(empty.merchant_name)
        self.assertEqual(empty.items, [])
        self.assertEqual(empty.raw_lines, [])

    def test_german_austrian_address_and_terminal_metadata_ignored(self) -> None:
        lines = [
            "BILLA",
            "Billa AG",
            "1150 WIEN",
            "MARIAHILFERSTRASSE 144",
            "Datum: 14.11.2026",
            "Zeit: 09:06",
            "Mari lenspitz 2.98",
            "Summe EUR 11.13",
            "AS-Zeit 14.11",
            "Beleg-Nr. 9822",
            "Trace-Nr. 346682",
            "VU-Nr. 43501194",
            "Terminal-ID 0000",
            "Bon-Nr: 5693",
            "Re-Nr: 114-01-3683",
            "Kassa: 108250225",
            "Pos:10",
            "Uhrzeit: 09:06:25",
            "Kundenbeleg",
            "Bezahlung Contactless",
            "Gegeben MC 11.13",
            "Betrag EUR 11.13",
        ]
        parsed = self.parser.parse(lines)
        self.assertEqual(parsed.merchant_name, "BILLA")
        self.assertEqual(parsed.transaction_date, "2026-11-14")
        self.assertEqual(parsed.transaction_time, "09:06")
        self.assertAlmostEqual(parsed.total or 0.0, 11.13, places=2)
        item_names = [it.name for it in parsed.items]
        self.assertEqual(item_names, ["Mari lenspitz"])

    def test_austrian_vat_suffix_two_prices_and_post_total_cutoff(self) -> None:
        lines = [
            "BTtzlnger embH",
            "Worstetetend Abertne",
            "Sholberggasse 24",
            "1050 Wien",
            "13.11.2026 1950.40 erkauf Albertna",
            "Stk AtlKelname E,rels G-Prels",
            "HD Kasekralner 7,30 21,90B",
            "Summe ine 21,90",
            "Mwst Netto Steuer Brutto",
            "B10,00 9 19,91 99 21,90",
            "Karte 21,90",
            "Tofa-EFTEUR 21.90",
        ]
        parsed = self.parser.parse(lines)
        self.assertEqual(parsed.merchant_name, "BTtzlnger embH")
        self.assertEqual(parsed.transaction_date, "2026-11-13")
        self.assertAlmostEqual(parsed.total or 0.0, 21.90, places=2)
        self.assertEqual(len(parsed.items), 1)
        self.assertEqual(parsed.items[0].name, "HD Kasekralner")
        self.assertEqual(parsed.items[0].quantity, 3.0)
        self.assertAlmostEqual(parsed.items[0].unit_price or 0.0, 7.30, places=2)
        self.assertAlmostEqual(parsed.items[0].total_price or 0.0, 21.90, places=2)


class TestQwenReceiptParser(unittest.TestCase):
    """Tests for QwenReceiptParser prompt, JSON extraction, mock generation, and fallback."""

    def test_default_model_id_and_prompt(self) -> None:
        self.assertEqual(DEFAULT_QWEN_MODEL_ID, "Qwen/Qwen2.5-3B-Instruct")
        messages = build_extraction_prompt(["스타벅스", "아메리카노 4,500", "합계 4,500"])
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("스타벅스", messages[1]["content"])
        self.assertIn("합계 4,500", messages[1]["content"])

    def test_extract_json_from_response_variants(self) -> None:
        plain = '{"merchant_name": "Cafe", "total": 4.5}'
        self.assertEqual(extract_json_from_response(plain)["total"], 4.5)

        fenced = 'Here is the result:\n```json\n{"merchant_name": "CU", "total": 3000}\n```\nDone!'
        self.assertEqual(extract_json_from_response(fenced)["merchant_name"], "CU")

        noisy = 'Sure! Extracted fields: {"merchant_name": "Lidl", "total": 12.40,} Hope this helps.'
        self.assertEqual(extract_json_from_response(noisy)["total"], 12.40)

        with self.assertRaises(ValueError):
            extract_json_from_response("I cannot read this receipt at all.")

        with self.assertRaises(ValueError):
            extract_json_from_response("")

    def test_qwen_parser_with_mocked_generate_fn(self) -> None:
        captured_messages: list[list[dict[str, str]]] = []

        def fake_generate(messages: list[dict[str, str]]) -> str:
            captured_messages.append(messages)
            return (
                "```json\n"
                + json.dumps(
                    {
                        "merchant_name": "이마트24",
                        "transaction_date": "2024-04-10",
                        "transaction_time": "12:05",
                        "subtotal": 2727,
                        "total_tax": 273,
                        "total": 3000,
                        "items": [
                            {
                                "name": "삼각김밥",
                                "quantity": 2,
                                "unit": "개",
                                "unit_price": 1500,
                                "total_price": 3000,
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n```"
            )

        parser = QwenReceiptParser(generate_fn=fake_generate)
        receipt = parser.parse(["이마트24", "삼각김밥 1,500 2 3,000", "합계 3,000원"])

        self.assertEqual(len(captured_messages), 1)
        self.assertEqual(receipt.parser_name, "qwen")
        self.assertEqual(receipt.merchant_name, "이마트24")
        self.assertEqual(receipt.total, 3000.0)
        self.assertEqual(len(receipt.items), 1)
        self.assertEqual(receipt.items[0].name, "삼각김밥")
        self.assertEqual(receipt.items[0].quantity, 2.0)

    def test_qwen_parser_fallback_on_malformed_json(self) -> None:
        def broken_generate(_messages: list[dict[str, str]]) -> str:
            return "Sorry, {not valid json at all!!!"

        parser = QwenReceiptParser(generate_fn=broken_generate)
        receipt = parser.parse(
            [
                "PARIS BAGUETTE",
                "2024-05-20 09:10",
                "Baguette 3.50",
                "TOTAL 3.50",
            ]
        )
        self.assertEqual(receipt.parser_name, "qwen_fallback")
        self.assertEqual(receipt.merchant_name, "PARIS BAGUETTE")
        self.assertEqual(receipt.transaction_date, "2024-05-20")
        self.assertEqual(receipt.total, 3.5)
        self.assertEqual(len(receipt.items), 1)


class TestKorieIEEvaluation(unittest.TestCase):
    """Tests for load_korie_ie_annotations and evaluate_structured_extraction."""

    def test_load_korie_annotations_file_and_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            # 1. Directory with two per-receipt JSON files (flat KORIE + entity-list).
            dir_path = tmp_path / "ie_dir"
            dir_path.mkdir()

            sample_flat = {
                "MerchantName": "스타벅스",
                "TransactionDate": "2024.03.15",
                "TransactionTime": "14:20",
                "Subtotal": "4,091",
                "TotalTax": "409",
                "Total": "4,500",
                "Description": ["아메리카노"],
                "Quantity": ["1"],
                "Price": ["4,500"],
                "TotalPrice": ["4,500"],
                "lines": ["스타벅스", "2024.03.15 14:20", "아메리카노 4,500", "합계 4,500"],
            }
            (dir_path / "01_receipt.json").write_text(
                json.dumps(sample_flat, ensure_ascii=False), encoding="utf-8"
            )

            sample_entities = {
                "entities": [
                    {"label": "MerchantName", "text": "GS25"},
                    {"label": "Item", "text": "콜라"},
                    {"label": "Quantity", "text": "2"},
                    {"label": "TotalPrice", "text": "3,000"},
                    {"label": "Total", "text": "3,000"},
                ]
            }
            (dir_path / "02_receipt.json").write_text(
                json.dumps(sample_entities, ensure_ascii=False), encoding="utf-8"
            )

            loaded_dir = load_korie_ie_annotations(dir_path)
            self.assertEqual(len(loaded_dir), 2)
            self.assertEqual(loaded_dir[0]["merchant_name"], "스타벅스")
            self.assertEqual(loaded_dir[0]["total"], 4500.0)
            self.assertEqual(loaded_dir[0]["items"][0]["name"], "아메리카노")
            self.assertEqual(loaded_dir[1]["merchant_name"], "GS25")
            self.assertEqual(loaded_dir[1]["items"][0]["name"], "콜라")
            self.assertEqual(loaded_dir[1]["items"][0]["total_price"], 3000.0)
            self.assertTrue(len(loaded_dir[1]["lines"]) > 0)

            # 2. Single JSON file containing a list of receipts.
            list_file = tmp_path / "all_ie.json"
            list_file.write_text(
                json.dumps([sample_flat, sample_entities], ensure_ascii=False),
                encoding="utf-8",
            )
            loaded_list = load_korie_ie_annotations(list_file)
            self.assertEqual(len(loaded_list), 2)

    def test_evaluate_perfect_and_partial_matches(self) -> None:
        ref = {
            "MerchantName": "스타벅스 강남점",
            "TransactionDate": "2024/03/15",
            "TransactionTime": "14:23:10",
            "Subtotal": "8,182",
            "TotalTax": "818",
            "Total": "9,000",
            "items": [
                {
                    "Description": "아메리카노",
                    "Quantity": 2,
                    "Price": 4500,
                    "TotalPrice": 9000,
                }
            ],
        }
        perfect_pred = ParsedReceipt(
            merchant_name="스타벅스강남점",  # normalized spacing match
            transaction_date="2024-03-15",
            transaction_time="14:23",  # HH:MM matches HH:MM:SS
            subtotal=8182.0,
            total_tax=818.0,
            total=9000.0,
            items=[
                ReceiptItem(
                    name="아메리카노",
                    quantity=2.0,
                    unit_price=4500.0,
                    total_price=9000.0,
                )
            ],
        )

        perfect_metrics = evaluate_structured_extraction([perfect_pred], [ref])
        self.assertAlmostEqual(perfect_metrics["precision"], 1.0)
        self.assertAlmostEqual(perfect_metrics["recall"], 1.0)
        self.assertAlmostEqual(perfect_metrics["overall_f1"], 1.0)
        self.assertEqual(perfect_metrics["num_samples"], 1)
        self.assertAlmostEqual(perfect_metrics["per_field_f1"]["total"], 1.0)
        self.assertAlmostEqual(perfect_metrics["per_field_f1"]["item_name"], 1.0)

        # Partial prediction: correct merchant & total, wrong tax, missing subtotal & items.
        partial_pred = ParsedReceipt(
            merchant_name="스타벅스 강남점",
            transaction_date="2024-03-15",
            transaction_time=None,
            subtotal=None,
            total_tax=500.0,  # wrong -> 1 FP, 1 FN
            total=9000.0,
            items=[],
        )
        partial_metrics = evaluate_structured_extraction([partial_pred], [ref])
        # TP = 3 (merchant, date, total), FP = 1 (wrong tax), FN = 7 (time, subtotal, wrong tax, 4 item fields)
        self.assertAlmostEqual(partial_metrics["precision"], 3 / 4)
        self.assertAlmostEqual(partial_metrics["recall"], 3 / 10)
        expected_f1 = 2 * (3 / 4) * (3 / 10) / ((3 / 4) + (3 / 10))
        self.assertAlmostEqual(partial_metrics["overall_f1"], expected_f1)
        self.assertAlmostEqual(partial_metrics["per_field_f1"]["total"], 1.0)
        self.assertAlmostEqual(partial_metrics["per_field_f1"]["total_tax"], 0.0)
        self.assertAlmostEqual(partial_metrics["per_field_f1"]["item_name"], 0.0)

    def test_evaluate_empty_and_length_mismatch(self) -> None:
        empty_metrics = evaluate_structured_extraction([], [])
        self.assertEqual(empty_metrics["overall_f1"], 0.0)
        self.assertEqual(empty_metrics["num_samples"], 0)

        with self.assertRaises(ValueError):
            evaluate_structured_extraction([ParsedReceipt()], [])

    def test_load_korie_ie_csv_and_comma_item_parsing(self) -> None:
        csv_content = (
            "image_name,Item_Name,class,Brand,Weight,Number of units,Size of units,Price,Total Price,Pack,Unit\n"
            'IMG00460,"01 냉동완두콩, 2,490, 1, 2,490",,,,1,,2490.0,2490.0,,\n'
            'IMG00378,"데일리콤마 오드 퍼퓸(나이, 3,000, 2, [1043654], 6,000",,,,2,,3000.0,6000.0,,\n'
            'IMG00044,"[1036971], 더블냉장고탈취제 (녹차+술), 3,000, 1, 3,000",,,,1,,3000.0,3000.0,,\n'
            'IMG00378,"페리오 스케일링케어 쿨링민, 1, [1038003], 2,000, 2,000",,,,1,,2000.0,2000.0,,\n'
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            # Even when saved with a .json suffix (as downloaded from Drive), CSV loads cleanly.
            csv_as_json = tmp_path / "korie_ie_test.json"
            csv_as_json.write_text(csv_content, encoding="utf-8")

            records = load_korie_ie_annotations(tmp_path)
            self.assertEqual(len(records), 3)  # grouped by image_name: 460, 378, 044
            by_id = {rec["id"]: rec for rec in records}
            self.assertEqual(len(by_id["IMG00378"]["items"]), 2)
            self.assertEqual(by_id["IMG00460"]["items"][0]["name"], "냉동완두콩")
            self.assertEqual(by_id["IMG00460"]["items"][0]["total_price"], 2490.0)
            self.assertEqual(by_id["IMG00044"]["items"][0]["name"], "더블냉장고탈취제 (녹차+술)")

            parser = RuleBasedReceiptParser()
            preds = [parser.parse(rec["lines"]) for rec in records]
            metrics = evaluate_structured_extraction(preds, records)
            self.assertAlmostEqual(metrics["overall_f1"], 1.0)
            self.assertIsNone(preds[0].merchant_name)


if __name__ == "__main__":
    unittest.main()
