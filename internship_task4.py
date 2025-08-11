import pandas as pd
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df=pd.read_csv('movies_metadata.csv')
print(df)

df.dropna(subset=['title', 'genres'], inplace=True)


if 'vote_average' not in df.columns:
    df['vote_average']='N/A'
else:
    df['vote_average']=df['vote_average'].apply(lambda x:x if pd.notnull(x) else'N/A')

def convert_genres(text):
    try:
        genres = ast.literal_eval(text)
        return " ".join([d['name'] for d in genres if 'name' in d])
    except:
        return ""

df['clean_genres']=df['genres'].apply(convert_genres)
df=df[df['clean_genres']!=""].reset_index(drop=True)

tfidfvec=TfidfVectorizer()
genre_matrix=tfidfvec.fit_transform(df['clean_genres'])

similarity=cosine_similarity(genre_matrix,dense_output=False)

def recommend_movie(movie_title):
    movie_title=movie_title.strip()
    matches=df[df['title'].str.strip().str.casefold()==movie_title.casefold()]
    if matches.empty:
        print("movie not found.please check the spelling")
        return 
    idx= matches.index[0]
    sim_scores=similarity[idx].toarray().flatten()
    sim_scores=list(enumerate(sim_scores))
    sim_scores=sorted(sim_scores,key=lambda x:x[1],reverse=True)
    print("top 5 recommendations similar to:")
    print(movie_title)
    count=0
    for i in sim_scores[1:]:
        title=df.iloc[i[0]]['title']
        rating=df.iloc[i[0]]['vote_average']
        if title.strip().casefold()!=movie_title.casefold():
            print(f"{title}(Rating:{rating:.1f})")
            count+=1
            if count==5:
                break
            if count==0:
                print("no similar movie found ")

movie_name=input("enter the movie name you have watched:")
recommend_movie(movie_name)









