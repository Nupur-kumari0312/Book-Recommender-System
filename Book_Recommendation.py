import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity    # collaborating filtering , to find similarity btw the books      
import pickle

books=pd.read_csv('files/Books.csv/Books.csv')
ratings=pd.read_csv('files/Ratings.csv/Ratings.csv')
users=pd.read_csv('files/Users.csv/Users.csv')

# print(books.head())
# print(users.head())
# print(ratings.head())
# print(books.shape)
# print(users.shape)
# print(ratings.shape)
# print(books.isnull().sum())    # to find the missing values
# print(users.isnull().sum())
# print(ratings.isnull().sum())
# print(books.duplicated().sum())
# print(users.duplicated().sum())
# print(ratings.duplicated().sum())

# ------------------------------ POPULARITY BASED RECOMMENDATION SYSTEM --------------------------------------------

ratings_with_name = ratings.merge(books,on='ISBN')    #will not include the books which is not present in books df    
num_rating_df = ratings_with_name.groupby('Book-Title').count()['Book-Rating'].reset_index()
num_rating_df.rename(columns={'Book-Rating':'num_ratings'},inplace=True)     # inplace=True will modify the original dataframe directly instead of creating new one. 
# print(num_rating_df)


# for avearge rating ----------------------------------------

ratings_with_name['Book-Rating'] = pd.to_numeric(ratings_with_name['Book-Rating'],errors='coerce')   # changing the dtype of Book-rating from 'str' to numeric , as we can not perfom mean operation on str
avg_rating_df = ratings_with_name.groupby('Book-Title')['Book-Rating'].mean().reset_index()
avg_rating_df.rename(columns={'Book-Rating':'avg_ratings'},inplace=True)     # inplace=True will modify the original dataframe directly instead of creating new one. 
# print(avg_rating_df)


# merging num_rating_df and avg_rating_df -----------------------------
popular_df = num_rating_df.merge(avg_rating_df,on='Book-Title')

# rating >=250 , sorting in desc , total 50 books ------------------------------
popular_df = popular_df[popular_df['num_ratings']>=250].sort_values('avg_ratings',ascending=False).head(50) 

# merging for book author , publisher and many more
popular_df = popular_df.merge(books,on='Book-Title').drop_duplicates('Book-Title')[['Book-Title','Book-Author','Image-URL-M','num_ratings','avg_ratings']]
# print(popular_df)




# ----------------------------- COLLABORATIVE FILTERING BASED RECOMMENDER SYSTEM------------------------------------------

# to find user who atleast rated 200 books ----------------------------
x = ratings_with_name.groupby('User-ID').count()['Book-Rating'] > 200         # user who had atleast rated 200 books 
user_who_rate_books = x[x].index             # boolean indexing for getting those user id 


# to find user-id matches in user_who_rate_books and ratings_with_name -------------------------
filtered_rating = ratings_with_name[ratings_with_name['User-ID'].isin(user_who_rate_books)]      # filtering rating from ratings_with_name to filtered_rating for user who had rated books more than 200 atleast 
# print(filtered_rating)   # o/p user who rated atleast 200 books 


# to find book with atleast rating 50 -------------------------------------
y = filtered_rating.groupby('Book-Title').count()['Book-Rating'] >= 50     # book having ratings greater then 50
famous_books = y[y].index
# print(famous_books)


# to filter book from filtered_rating that are present in famous_book too ---------------------------
final_ratings = filtered_rating[filtered_rating['Book-Title'].isin(famous_books)]
# print(final_ratings)


# using pivot table changing row and column and values -------------------------------------------
pt = final_ratings.pivot_table(index='Book-Title',columns='User-ID',values='Book-Rating')
pt.fillna(0,inplace=True)     # for nan value , changing it to 0 
# print(pt)


# to find similarity btw the books using cosine_similarity() -------------------------------------------
similarity_score = cosine_similarity(pt)
# print(similarity_score[0])  # similarity_score of 0th index book with itself and other books


#  to recommend a book
def recommend(book_name):
    # find index of the book
    index = np.where(pt.index==book_name)[0][0]

    #  get similarity scores
    similar_items = sorted(list(enumerate(similarity_score[index])),key=lambda x:x[1], reverse=True )[1:9]      # similarity_score[index] -- provide similarity btw books , enumerate -- add index to each value , list conversion for sorting , sorts based on similarity scores -- x[1] second value , reverse=True -- desc order , [1:5] -- slicing top 4 , x:x[1] for each item use its 2nd value  x[0]-- include 1st value which is the book itself(similarity of 1st with 1st)

    # print recommended books
    data = []
    for i in similar_items:
        # print(pt.index[i[0]])     # converts index to actual book name
        # print(pt.index[545])     # it print book name on that index
        item = []
        temp_df = books[books['Book-Title'] == pt.index[i[0]]]
        item.extend(list(temp_df.drop_duplicates('Book-Title')['Book-Title'].values))
        item.extend(list(temp_df.drop_duplicates('Book-Title')['Book-Author'].values))
        item.extend(list(temp_df.drop_duplicates('Book-Title')['Image-URL-M'].values))

        data.append(item)

    return data  
 
# recommend('Message in a Bottle')       # o/p 5 book name, having similarities
 


# to export popular_df to a pickle file
pickle.dump(popular_df,open('popular.pkl','wb')) 


# to export recommended books
pickle.dump(pt,open('pt.pkl','wb'))
pickle.dump(books,open('books.pkl','wb'))
pickle.dump(similarity_score,open('similarity_score.pkl','wb'))
