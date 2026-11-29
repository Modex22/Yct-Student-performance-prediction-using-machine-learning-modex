import pdfplumber

pdf = pdfplumber.open(r'c:\Users\USER\Downloads\Telegram Desktop\Student_Performance_Prediction_Complete_88_Pages (1).pdf')
for i, page in enumerate(pdf.pages[30:60]):
    text = page.extract_text()
    if text:
        text = text.encode('ascii', 'ignore').decode('ascii')
        print(f'--- Page {i+31} ---')
        print(text[:1000])
        print()