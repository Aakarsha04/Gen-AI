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
from importlib.resources import files
from symspellpy import SymSpell,Verbosity


class Text_cleaning:
    def __init__(self,data):
        self.data=data
        self.sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        path = files("symspellpy") / "frequency_dictionary_en_82_765.txt"
        self.sym_spell.load_dictionary(str(path), term_index=0, count_index=1)
    def remove_html(self):
        self.data=re.sub(r'<[^>]+>',"",self.data)
        return self.data
    def remove_url(self):
        self.data=re.sub(r'https?://\S+|www\.\S+',"",self.data)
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
            suggestions = self.sym_spell.lookup(word, Verbosity.TOP, max_edit_distance=2)
            corrected.append(suggestions[0].term if suggestions else word)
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





    
        


