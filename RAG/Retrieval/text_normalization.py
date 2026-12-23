from langchain_community.document_loaders import TextLoader,PyPDFLoader
import re
from pathlib import Path
import emoji
import contractions
from textblob import TextBlob
import string
from nltk.stem import PorterStemmer,SnowballStemmer,LancasterStemmer,WordNetLemmatizer
from nltk.tokenize import word_tokenize
import spacy
from symspellpy import SymSpell,Verbosity


class Text_cleaning:
    def __init__(self,data):
        self.data=data
    def remove_html(self):
        self.data=re.sub(r'<[^>]+>',"",self.data)
        return self.data
    def to_lower(self):
        self.data=self.data.lower()
        return self.data
    def remove_Extra_Space(self):
        self.data=re.sub(r'\s+'," ",self.data)
        return self.data
    def remove_Special_Characters(self):
        self.data=re.sub(r'[^A-Za-z0-9 .]'," ",self.data)
        return self.data
    def remove_url(self):
        self.data=re.sub(r'https?://\S+|www\.\S+',"",self.data)
        return self.data
    def remove_duplicates(self):
        data_list=re.split(r'[!.?,]',self.data)
        updated_list=[]
        for data in data_list:
            data=data.strip()
            if data and data not in updated_list:
                updated_list.append(data)
        self.data=" ".join(updated_list)
        return self.data
    def handling_emojis(self):
        self.data=emoji.demojize(self.data)
        return self.data
    def expanding_the_words(self):
        self.data=contractions.fix(self.data)
        return self.data
    # def correct_the_words(self):
    #     self.data=str(TextBlob(self.data).correct())
    #     return self.data
    def correct_the_words(self):
        words = self.data.split()
        corrected = []

        for word in words:
            suggestions = sym_spell.lookup(
                word,
                Verbosity.TOP,
                max_edit_distance=2
            )

            corrected.append(
                suggestions[0].term if suggestions else word
            )

        self.data = " ".join(corrected)
        return self.data
    def remove_punctuation(self):
        punc=string.punctuation
        self.data=re.sub(f'[{re.escape(punc)}]'," ",self.data)
        return self.data
    def Lemmatization(self,op):
        if op==1:
            wn=WordNetLemmatizer()
            self.temp=[]
            self.tokens = word_tokenize(self.data)
            for token in self.tokens:
                self.temp.append(wn.lemmatize(token))
            self.data=" ".join(self.temp)
            return self.data
                
        elif op==2:
            self.nlp=spacy.load('en_core_web_sm')
            self.tokens=self.nlp(self.data)
            self.temp=[]
            for token in self.tokens:
                self.temp.append(token.lemma_)
            self.data=" ".join(self.temp)
            return self.data
    def Stemming(self,op):
        self.tokens = word_tokenize(self.data)
        if op==1:
            ps=PorterStemmer()
            self.temp=[]
            for token in self.tokens:
                self.temp.append(ps.stem(token))
            self.data=" ".join(self.temp)
            return self.data
        elif op==2:
            ls=LancasterStemmer()
            self.temp=[]
            for token in self.tokens:
                self.temp.append(ls.stem(token))
            self.data=" ".join(self.temp)
            return self.data
        elif op==3:
            sb=SnowballStemmer('english')
            self.temp=[]
            for token in self.tokens:
                self.temp.append(sb.stem(token))
            self.data=" ".join(self.temp)
            return self.data
    def cleaned_data(self):
        return self.data

file_path = Path(input("Enter file path: "))
if file_path.suffix.lower() == ".txt":
    loader = TextLoader(str(file_path), encoding="utf-8")

elif file_path.suffix.lower() == ".pdf":
    loader = PyPDFLoader(str(file_path))
pages = loader.load()
data = "\n".join(
    page.page_content for page in pages
)
cleaned_text=Text_cleaning(data)
# cleaned_text.to_lower()
# print(cleaned_text.remove_Extra_Space())
# print(cleaned_text.remove_Special_Characters())
# print(cleaned_text.remove_url())
# cleaned_text.remove_html()
# print(cleaned_text.remove_duplicates())
# print(cleaned_text.handling_emojis())
# print(cleaned_text.expanding_the_words())
# print(cleaned_text.correct_the_words())
sym_spell = SymSpell(
    max_dictionary_edit_distance=2,
    prefix_length=7
)

sym_spell.load_dictionary(
    "frequency_dictionary_en_82_765.txt",
    term_index=0,
    count_index=1
)


while True:

    print("\n----- TEXT NORMALIZATION MENU -----")
    print("1. Convert to Lowercase")
    print("2. Remove Extra Spaces")
    print("3. Remove Special Characters")
    print("4. Remove URLs")
    print("5. Remove HTML Tags")
    print("6. Remove Duplicate Sentences")
    print("7. Handle Emojis")
    print("8. Expand Contractions")
    print("9. Correct Spelling")
    print("10. Remove Punctuation")
    print("11. Lemmatization")
    print("12. Stemming")
    print("13. Display Cleaned Data")
    print("14. Exit")

    choice = int(input("\nSelect an option: "))

    match choice:

        case 1:
            print(cleaned_text.to_lower())

        case 2:
            print(cleaned_text.remove_Extra_Space())

        case 3:
            print(cleaned_text.remove_Special_Characters())

        case 4:
            print(cleaned_text.remove_url())

        case 5:
            print(cleaned_text.remove_html())

        case 6:
            print(cleaned_text.remove_duplicates())

        case 7:
            print(cleaned_text.handling_emojis())

        case 8:
            print(cleaned_text.expanding_the_words())

        case 9:
            print(cleaned_text.correct_the_words())

        case 10:
            print(cleaned_text.remove_punctuation())
        case 11:
            print("1. NLTK")
            print("2. Spacy")
            
            option = int(input("Enter your option: "))
            
            print(cleaned_text.Lemmatization(option))
        case 12:

            print("1. Porter Stemmer")
            print("2. Lancaster Stemmer")
            print("3. Snowball Stemmer")

            option = int(input("Enter your option: "))
            print(cleaned_text.Stemming(option))
        case 13:
            print(cleaned_text.cleaned_data())

        case 14:
            print("Exiting normalization...")
            break

        case _:
            print("Invalid option. Please select again.")


