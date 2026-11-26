import json
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
R = "/mnt/user-data/outputs/Ibeh"
cat = json.load(open(f"{R}/data/nl_orders/catalogue.json"))
test = [json.loads(l) for l in open(f"{R}/data/nl_orders/test.jsonl")]
noisy = {r["source_id"]: r for r in (json.loads(l) for l in open(f"{R}/data/nl_orders/test_noisy.jsonl"))}
asst = [r for r in json.load(open(f"{R}/results/assistant/assistant_results.json"))["rows"] if r["mode"] == "frontier"]
ov = {(o["id"], o["lang"]): o for o in json.load(open(f"{R}/results/assistant/manual_review.json"))["overrides"]}
LANG = {"en": "English", "pcm": "Nigerian Pidgin", "mix": "Mixed"}
F = "Arial"; HDR = PatternFill("solid", fgColor="1F3864"); INP = PatternFill("solid", fgColor="FFF2CC")
EX = PatternFill("solid", fgColor="E2EFDA"); thin = Side(style="thin", color="BFBFBF")
wb = Workbook()

def sheet(ws, headers, widths, rows, n_input, example=None):
    ws.append(headers)
    for c in ws[1]:
        c.font = Font(name=F, bold=True, color="FFFFFF"); c.fill = HDR
        c.alignment = Alignment(wrap_text=True, vertical="top")
    if example:
        ws.append(example)
        for c in ws[ws.max_row]:
            c.font = Font(name=F, italic=True, color="375623"); c.fill = EX
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for r in rows:
        ws.append(r + [None] * n_input)
        for i, c in enumerate(ws[ws.max_row]):
            c.font = Font(name=F); c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = Border(bottom=thin)
            if i >= len(headers) - n_input:
                c.fill = INP
    for i, w in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = w
    ws.freeze_panes = "A2"

# 1. instructions
ws = wb.active; ws.title = "Instructions"
lines = [
 ("Independent review of the language test data", True),
 ("Project: Agentic supply chain for smart cities (Lagos). Student: Jude Kelechi Ibeh, University of Lagos.", False),
 ("", False),
 ("Why this review is needed", True),
 ("The 137 order messages and the 38 assistant questions were written by the student, who also wrote the rule parser. "
  "An independent fluent speaker of Nigerian Pidgin is asked to judge whether the Pidgin and mixed messages read like "
  "what a Lagos customer, trader or driver would actually write, whether each message's expected answer (its label) is "
  "right, and whether the assistants' Pidgin answers are understandable and correct.", False),
 ("", False),
 ("Who should review", True),
 ("A native or fluent speaker of Nigerian Pidgin who lives or has lived in Lagos, who did not write any of the "
  "messages, and who has no stake in the results. Ideally two reviewers work separately so that agreement can be "
  "measured (Cohen's kappa).", False),
 ("", False),
 ("What to do", True),
 ("1. Fill in the 'Reviewer' sheet first.", False),
 ("2. Only edit the yellow cells. The green row at the top of each sheet is a worked example; leave it as it is.", False),
 ("3. 'Orders - clean': for every message, rate how natural it is (1 = nobody would write this, 5 = very natural), "
  "say whether the label is right (Y/N), and if not, write the correct label. A better wording is welcome.", False),
 ("4. 'Orders - misspelt': say whether the typing errors look like real typing errors (Y/N).", False),
 ("5. 'Assistant': rate how natural the question is, how understandable the assistant's Pidgin is (1-5), and whether "
  "the answer is correct and complete given the expected value (Y/N). English rows only need the correctness column.", False),
 ("6. Do not look at the system's own scores before finishing; the 'auto' and 'reviewed' columns are for comparison afterwards.", False),
 ("", False),
 ("How the results will be used", True),
 ("Messages rated 1-2 or with a wrong label will be reported, corrected and re-scored, and the thesis and paper will "
  "report the agreement between the reviewer and the original labels. The reviewer will be acknowledged by name "
  "unless they prefer otherwise.", False),
 ("", False),
 ("Labels", True),
 ("Intents: " + ", ".join(cat["intents"]), False),
 ("Products: " + "; ".join(f"{k} = {v}" for k, v in cat["products"].items()), False),
 ("Zones: " + "; ".join(f"{k} = {v}" for k, v in cat["zones"].items()), False),
]
for t, b in lines:
    ws.append([t]); c = ws.cell(ws.max_row, 1)
    c.font = Font(name=F, bold=b, size=12 if b else 10); c.alignment = Alignment(wrap_text=True, vertical="top")
ws.column_dimensions["A"].width = 120

# 2. reviewer
ws = wb.create_sheet("Reviewer")
for k in ["Name", "Contact", "First language(s)", "How you learned Nigerian Pidgin", "Years lived in Lagos",
          "Relationship to the student or project (independence)", "Date of review",
          "May we acknowledge you by name? (Y/N)"]:
    ws.append([k, None]); ws.cell(ws.max_row, 1).font = Font(name=F, bold=True)
    ws.cell(ws.max_row, 2).fill = INP; ws.cell(ws.max_row, 2).font = Font(name=F)
ws.column_dimensions["A"].width = 52; ws.column_dimensions["B"].width = 60

def label(r):
    z = cat["zones"].get(r["zone"], r["zone"]) if r.get("zone") else ""
    return f'{r["intent"]}; product={r.get("sku") or "-"}; qty={r.get("qty") or "-"}; zone={z or "-"}; order={r.get("order_id") or "-"}'

# 3. clean orders
ws = wb.create_sheet("Orders - clean")
H = ["ID", "Language (as labelled)", "Message", "Expected label", "Natural? (1-5)", "Label right? (Y/N)",
     "Correct label (if N)", "Better wording (optional)", "Comment"]
sheet(ws, H, [7, 14, 50, 46, 10, 10, 30, 36, 30],
      [[r["id"], LANG.get(r["lang"], r["lang"]), r["text"], label(r)] for r in test], 5,
      example=["e.g.", "Nigerian Pidgin", "Abeg bring two bag rice come Mile 12", "place_order; product=rice_50kg; qty=2; zone=Mile 12; order=-",
               5, "Y", "", "", "Very natural"])
dv = DataValidation(type="whole", operator="between", formula1=1, formula2=5); ws.add_data_validation(dv); dv.add(f"E3:E{ws.max_row}")
dv2 = DataValidation(type="list", formula1='"Y,N"'); ws.add_data_validation(dv2); dv2.add(f"F3:F{ws.max_row}")

# 4. misspelt
ws = wb.create_sheet("Orders - misspelt")
H = ["ID", "Clean ID", "Language", "Misspelt message", "Clean message", "Realistic typing errors? (Y/N)", "Comment"]
rows = [[noisy[r["id"]]["id"], r["id"], LANG.get(r["lang"], r["lang"]), noisy[r["id"]]["text"], r["text"]] for r in test]
sheet(ws, H, [7, 9, 14, 48, 48, 14, 30], rows, 2,
      example=["e.g.", "t001", "English", "Pleasee deliver two bag of rice to Mile 12", "Please deliver two bags of rice to Mile 12", "Y", ""])
dv3 = DataValidation(type="list", formula1='"Y,N"'); ws.add_data_validation(dv3); dv3.add(f"F3:F{ws.max_row}")

# 5. assistant
ws = wb.create_sheet("Assistant")
H = ["ID", "Role", "Language", "Question", "Assistant's answer (Claude Sonnet 5.5)", "Expected values", "Auto score",
     "Student's reading", "Question natural? (1-5, Pidgin only)", "Answer understandable? (1-5, Pidgin only)",
     "Answer correct and complete? (Y/N)", "Comment"]
rows = []
for r in asst:
    rev = ov.get((r["id"], r["lang"]))
    rows.append([r["id"], r["role"], r["lang"].capitalize(), r["question"], r["answer"], json.dumps(r.get("expected"), ensure_ascii=False),
                 "correct" if r["correct"] else "wrong", ("wrong: " + rev["reason"]) if rev else ("correct" if r["correct"] else "wrong")])
sheet(ws, H, [10, 10, 9, 40, 60, 22, 9, 22, 12, 12, 12, 30], rows, 4,
      example=["e.g.", "driver", "Pidgin", "How much I don make today after fuel?", "(answer text)", '{"numbers": [13050]}', "correct", "correct", 4, 5, "Y", ""])
wb.save(f"{R}/docs/pidgin_review/Pidgin_review_pack.xlsx")
print(len(test), len(rows))
