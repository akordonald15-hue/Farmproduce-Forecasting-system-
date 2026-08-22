from pathlib import Path
import html
import textwrap

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "SEN410_Lab_Report_Ukemeobong_Stanley_Etuk.pdf"

STUDENT = {
    "Name": "Ukemeobong Stanley Etuk",
    "Matriculation Number": "2024/A/SENG/0086",
    "Department": "Software Engineering",
    "Email Address": "ukemeobong.etuk@miva.edu.ng",
}

DIAGRAMS = [
    (
        "Exercise 1: LMS UML Class Diagram",
        ROOT / "diagrams" / "Exercise1_Stanley_LMS_Class_Diagram.drawio.png",
    ),
    (
        "Exercise 1: LMS UML Component Diagram",
        ROOT / "diagrams" / "Exercise1_Stanley_LMS_Component_Diagram.drawio.png",
    ),
    (
        "Exercise 4: Multi-Tiered E-commerce Component Diagram",
        ROOT / "diagrams" / "Exercise4_Stanley_Ecommerce_Component_Diagram.drawio.png",
    ),
]

EXERCISE_2_FILES = [
    "src/exercise2/stanley/products/Product.java",
    "src/exercise2/stanley/products/ElectronicsProduct.java",
    "src/exercise2/stanley/products/FurnitureProduct.java",
    "src/exercise2/stanley/products/InventoryManager.java",
    "src/exercise2/stanley/products/ProductFactory.java",
    "src/exercise2/stanley/products/AbstractProductFactory.java",
    "src/exercise2/stanley/products/Smartphone.java",
    "src/exercise2/stanley/products/Laptop.java",
    "src/exercise2/stanley/products/Sofa.java",
    "src/exercise2/stanley/products/OfficeDesk.java",
    "src/exercise2/stanley/products/ElectronicsFactory.java",
    "src/exercise2/stanley/products/FurnitureFactory.java",
    "src/exercise2/stanley/products/Main.java",
]

EXERCISE_3_FILES = [
    "src/exercise3/stanley/notifications/NotificationClient.java",
    "src/exercise3/stanley/notifications/LegacyAlertEngine.java",
    "src/exercise3/stanley/notifications/LegacyAlertAdapter.java",
    "src/exercise3/stanley/notifications/NotificationSubscriber.java",
    "src/exercise3/stanley/notifications/NotificationPublisher.java",
    "src/exercise3/stanley/notifications/EmailNotificationSubscriber.java",
    "src/exercise3/stanley/notifications/SmsNotificationSubscriber.java",
    "src/exercise3/stanley/notifications/PushNotificationSubscriber.java",
    "src/exercise3/stanley/notifications/DynamicNotificationCenter.java",
    "src/exercise3/stanley/notifications/Main.java",
]


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(A4[0] - 0.55 * inch, 0.35 * inch, f"Page {doc.page}")
    canvas.restoreState()


def scaled_image(path, max_width, max_height):
    with PILImage.open(path) as image:
        width, height = image.size

    ratio = min(max_width / width, max_height / height)
    return Image(str(path), width=width * ratio, height=height * ratio)


def wrapped_code(text, width=112):
    wrapped_lines = []
    for line in text.splitlines():
        if len(line) <= width:
            wrapped_lines.append(line)
            continue

        indent = len(line) - len(line.lstrip(" "))
        continuation = " " * min(indent + 4, 16)
        wrapped_lines.extend(
            textwrap.wrap(
                line,
                width=width,
                subsequent_indent=continuation,
                replace_whitespace=False,
                drop_whitespace=False,
                break_long_words=True,
                break_on_hyphens=False,
            )
        )
    return "\n".join(wrapped_lines)


def add_code_file(story, relative_path, styles):
    path = ROOT / relative_path
    code = path.read_text(encoding="utf-8")
    story.append(Paragraph(html.escape(relative_path), styles["CodeFileTitle"]))
    story.append(Preformatted(wrapped_code(code), styles["CodeBlock"]))
    story.append(Spacer(1, 0.12 * inch))


def build_pdf():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontSize=18,
            leading=24,
            spaceAfter=24,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionTitle",
            parent=styles["Heading1"],
            fontSize=14,
            leading=18,
            spaceBefore=8,
            spaceAfter=10,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodySmall",
            parent=styles["BodyText"],
            fontSize=9,
            leading=12,
            alignment=TA_LEFT,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CodeFileTitle",
            parent=styles["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=11,
            textColor=colors.HexColor("#1f2937"),
            spaceBefore=6,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CodeBlock",
            fontName="Courier",
            fontSize=6.5,
            leading=8.2,
            leftIndent=6,
            rightIndent=6,
            borderWidth=0.35,
            borderColor=colors.HexColor("#d1d5db"),
            borderPadding=5,
            backColor=colors.HexColor("#f8fafc"),
            spaceAfter=4,
        )
    )

    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="SEN 410 Software Architecture and Design Lab Exercises",
        author=STUDENT["Name"],
    )

    story = []
    story.append(Spacer(1, 1.1 * inch))
    story.append(Paragraph("SEN 410: Software Architecture and Design Lab Exercises", styles["CoverTitle"]))
    story.append(
        Paragraph(
            "Submission Report",
            ParagraphStyle(
                "ReportLabel",
                parent=styles["Heading2"],
                alignment=TA_CENTER,
                fontSize=14,
                leading=18,
                spaceAfter=30,
            ),
        )
    )

    table_data = [[Paragraph(f"<b>{key}</b>", styles["BodySmall"]), value] for key, value in STUDENT.items()]
    table = Table(table_data, colWidths=[2.0 * inch, 4.2 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#374151")),
                ("INNERGRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#9ca3af")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef2ff")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("FONTSIZE", (1, 0), (1, -1), 10),
                ("LEADING", (1, 0), (1, -1), 13),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 0.45 * inch))
    story.append(
        Paragraph(
            "This PDF contains the required UML/component diagrams and embedded Java source code for the lab exercises.",
            styles["BodyText"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("Diagram Exercises", styles["SectionTitle"]))
    story.append(Paragraph("The following pages contain the exported diagram images for Exercise 1 and Exercise 4.", styles["BodyText"]))

    for title, path in DIAGRAMS:
        story.append(PageBreak())
        story.append(Paragraph(title, styles["SectionTitle"]))
        story.append(Spacer(1, 0.1 * inch))
        story.append(scaled_image(path, doc.width, doc.height - 0.8 * inch))

    story.append(PageBreak())
    story.append(Paragraph("Exercise 2: Creational Design Patterns", styles["SectionTitle"]))
    story.append(
        Paragraph(
            "Java implementation of Singleton, Factory, and Abstract Factory patterns for a Product Management System.",
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 0.1 * inch))
    for relative_path in EXERCISE_2_FILES:
        add_code_file(story, relative_path, styles)

    story.append(PageBreak())
    story.append(Paragraph("Exercise 3: Adapter and Observer Design Patterns", styles["SectionTitle"]))
    story.append(
        Paragraph(
            "Java implementation of the Adapter and Observer patterns for a Dynamic Notification System.",
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 0.1 * inch))
    for relative_path in EXERCISE_3_FILES:
        add_code_file(story, relative_path, styles)

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)


if __name__ == "__main__":
    build_pdf()
    print(OUTPUT)
