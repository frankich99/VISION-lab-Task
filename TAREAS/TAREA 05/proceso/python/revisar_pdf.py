"""Genera vistas de revisión del PDF y verifica que sus bloques queden en página."""
import json
from math import ceil

import pymupdf
from PIL import Image, ImageDraw
from preparar_datos import WORK


def review():
    output = WORK / "revision_pdf"
    output.mkdir(exist_ok=True)
    doc = pymupdf.open(WORK / "latex/main.pdf")
    columns, cell_w, cell_h = 4, 330, 490
    contact = Image.new("RGB",(columns*cell_w,ceil(len(doc)/columns)*cell_h),"#dce2e9")
    draw = ImageDraw.Draw(contact)
    outside, pages = [], []
    for i,page in enumerate(doc):
        pix = page.get_pixmap(matrix=pymupdf.Matrix(1,1))
        path = output / f"pagina_{i+1:02d}.png"
        pix.save(path)
        im = Image.open(path).convert("RGB")
        im.thumbnail((cell_w-16,cell_h-30))
        x, y = (i%columns)*cell_w, (i//columns)*cell_h
        contact.paste(im,(x+(cell_w-im.width)//2,y+22))
        draw.text((x+10,y+5),f"Página {i+1}",fill="#0f172a")
        for block in page.get_text("blocks"):
            rect = pymupdf.Rect(block[:4])
            if not (page.rect + (-2,-2,2,2)).contains(rect):
                outside.append({"page":i+1,"bbox":list(rect)})
        pages.append({"page":i+1,"text_characters":len(page.get_text())})
    contact.save(output / "contacto_pdf.png")
    report = {"n_pages":len(doc),"blocks_outside_page":outside,"pages":pages}
    (WORK / "resultados/revision_pdf.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Revisión visual:",output / "contacto_pdf.png")
    print("Bloques fuera de página:",len(outside))


if __name__ == "__main__":
    review()
