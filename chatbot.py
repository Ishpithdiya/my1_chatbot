from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

from training_data import training_sentenses
from training_data import training_labels

from responses import responses

vectorizer = CountVectorizer()

X = vectorizer.fit_transform(training_sentenses)

model = MultinomialNB()
model.fit(X, training_labels)

def get_response(user_input):
    user_vector = vectorizer.transform([user_input])
    intent = model.predict(user_vector)[0]
    return responses[intent]

print("chatbot Strated")
print("Type 'quit' to stop")

while True:
    user_input = input("you:")

    if user_input.lower() == "quit":
        print("Bot: Goodbye!")
        break

    response = get_response(user_input)
    print(f"Bot: {response}")