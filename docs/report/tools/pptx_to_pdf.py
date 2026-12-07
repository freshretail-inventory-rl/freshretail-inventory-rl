"""Convert the .pptx deck to PDF with LibreOffice, without its Hangul-Latin auto-spacing.

LibreOffice adds a gap between Korean and Latin/digit text ("14 일") unless the paragraph option
"Apply spacing between Asian and non-Asian text" (ParaIsCharacterDistance) is off. This script turns it off
in every text box and table cell, then exports the PDF. Chart labels keep LibreOffice's spacing.

Run it with the Python bundled with LibreOffice (it has the `uno` module), from the repository root:
    Linux:  /opt/libreoffice*/program/python docs/report/tools/pptx_to_pdf.py \
                docs/report/freshretail_inventory_rl.pptx docs/report/freshretail_inventory_rl.pdf
    macOS:  /Applications/LibreOffice.app/Contents/Resources/python docs/report/tools/pptx_to_pdf.py ...
Set SOFFICE to the soffice binary if it is not found next to that Python or on PATH.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import uno
from com.sun.star.beans import PropertyValue


def prop(name, value):
    p = PropertyValue()
    p.Name, p.Value = name, value
    return p


def find_soffice():
    here = Path(sys.executable).resolve().parent
    for cand in (os.environ.get("SOFFICE"), here / "soffice", here.parent / "MacOS" / "soffice", shutil.which("soffice")):
        if cand and Path(cand).exists():
            return str(cand)
    sys.exit("soffice not found; set SOFFICE=/path/to/soffice")


def no_gap(text):
    paragraphs = text.createEnumeration()
    while paragraphs.hasMoreElements():
        paragraphs.nextElement().ParaIsCharacterDistance = False


def fix_shape(shape):
    kind = shape.ShapeType
    if kind.endswith("GroupShape"):
        for i in range(shape.getCount()):
            fix_shape(shape.getByIndex(i))
    elif kind.endswith("TableShape"):
        table = shape.Model
        for r in range(table.Rows.Count):
            for c in range(table.Columns.Count):
                no_gap(table.getCellByPosition(c, r).getText())
    elif shape.supportsService("com.sun.star.drawing.Text"):
        no_gap(shape)


def connect(office, pipe, timeout=60):
    local = uno.getComponentContext()
    resolver = local.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", local)
    for _ in range(timeout):
        if office.poll() is not None:
            sys.exit("soffice exited before accepting a connection")
        try:
            return resolver.resolve(f"uno:pipe,name={pipe};urp;StarOffice.ComponentContext")
        except Exception:
            time.sleep(1)
    sys.exit("could not connect to LibreOffice")


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: pptx_to_pdf.py IN.pptx OUT.pdf")
    src, out = (Path(p).resolve() for p in sys.argv[1:3])
    pipe = f"pptx2pdf_{os.getpid()}"  # private channel, so a leftover office instance is never reused
    with tempfile.TemporaryDirectory() as profile:
        office = subprocess.Popen([find_soffice(), "--headless", "--invisible", "--norestore",
                                   f"-env:UserInstallation={Path(profile).as_uri()}", f"--accept=pipe,name={pipe};urp;"])
        desktop = None
        try:
            ctx = connect(office, pipe)
            desktop = ctx.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", ctx)
            doc = desktop.loadComponentFromURL(src.as_uri(), "_blank", 0, (prop("Hidden", True),))
            pages = doc.DrawPages
            for i in range(pages.Count):
                page = pages.getByIndex(i)
                for j in range(page.Count):
                    fix_shape(page.getByIndex(j))
            doc.storeToURL(out.as_uri(), (prop("FilterName", "impress_pdf_Export"),))
            doc.close(True)
        finally:
            # On Linux soffice is a wrapper around soffice.bin, so ask office itself to quit before signalling.
            try:
                if desktop is not None:
                    desktop.terminate()
                else:
                    office.terminate()
            except Exception:
                pass  # the bridge drops while office shuts down
            try:
                office.wait(timeout=30)
            except subprocess.TimeoutExpired:
                office.kill()
    print(out)


if __name__ == "__main__":
    main()
