# Local textbook setup

Obtain textbooks from the [official NCERT Textbooks PDF page](https://ncert.nic.in/textbook.php) for personal reference, following its copyright terms. Choose class, subject, book, and individual chapter. Save PDFs under data/ncert/12th/Physics/, data/ncert/12th/Chemistry/, data/ncert/12th/Biology/ (likewise 11th). Nested book-part folders are supported.

For a direct official PDF URL, use:

    python -m scripts.download_ncert URL --class 12th --subject Physics --name chapter-01.pdf

If you have the separate private dataset archive from your Drive, extract its ncert/ folder inside data/ (not inside data/ncert/). Alternatively set DATA_DIR in .env to the absolute path of your local dataset folder. The recovered science collection has 28 PDFs (7 Biology, 7 Chemistry, 14 Physics); some are preliminaries or answer keys, not complete curricula. Class 11 is not included.

Do not publish NCERT PDFs, extracted chunks or vector indexes. Use rights-cleared documents for public deployment. PDF page numbers are file-relative.
