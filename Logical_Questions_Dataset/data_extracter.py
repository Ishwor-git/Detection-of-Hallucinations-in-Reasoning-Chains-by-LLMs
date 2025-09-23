from pypdf import PdfReader


reader = PdfReader(r"C:\\Users\\rhyth\\OneDrive\\Documents\\fusemachines\\Project\\data\\logicial_data_BOOK.pdf")


all_text = ""
for page in reader.pages:
    all_text += page.extract_text() + "\n"
print(all_text[:1000])

with open("logical_data.txt", "w", encoding="utf-8") as f:
    f.write(all_text)