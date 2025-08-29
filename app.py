import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from nltk.sentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud
import nltk
from collections import Counter
import re

# Download the required NLTK data
nltk.download("vader_lexicon")

# Function to preprocess the chat data
def preprocess(data):
    messages = []
    dates = []
    for line in data.split("\n"):
        if ", " in line and " - " in line:  # Check for timestamp pattern
            try:
                date_time, message = line.split(" - ", 1)
                if ": " in message:
                    user, message = message.split(": ", 1)
                else:
                    user = "Notification"
                messages.append(message)
                dates.append(date_time)
            except ValueError:
                # Skip lines that don't match the expected format
                continue
    df = pd.DataFrame({"user_message": messages, "message_date": dates})
    df["message_date"] = pd.to_datetime(df["message_date"], errors="coerce")
    df.dropna(subset=["message_date"], inplace=True)
    df.rename(columns={"message_date": "date"}, inplace=True)
    return df


# Function for sentiment and emotion analysis
def analyze_sentiment(messages):
    sia = SentimentIntensityAnalyzer()
    sentiments = messages.apply(lambda x: sia.polarity_scores(x)["compound"])
    avg_sentiment = sentiments.mean()
    if avg_sentiment > 0.2:
        sentiment_type = "Good 😊"
    elif avg_sentiment < -0.2:
        sentiment_type = "Bad 😞"
    else:
        sentiment_type = "Neutral 😐"

    # Emotions based on sentiment score
    if avg_sentiment > 0.5:
        emotion = "Joyful"
    elif avg_sentiment < -0.5:
        emotion = "Angry or Sad"
    else:
        emotion = "Calm or Neutral"

    return sentiment_type, avg_sentiment, emotion


# Function to extract most used words
def get_most_used_words(messages, num_words=10):
    text = " ".join(messages)
    text = re.sub(r"http\S+", "", text)  # Remove URLs
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # Remove non-alphabetic characters
    text = text.lower()
    words = text.split()
    common_words = Counter(words).most_common(num_words)
    return common_words


# App Configuration
st.set_page_config(page_title="WhatsApp Chat Analyzer", layout="wide")

# Sidebar Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Analyze Chat"])

if page == "Home":
    # Home Page
    st.title("📊 WhatsApp Chat Analyzer")
    st.write(
        """
        Welcome to the WhatsApp Chat Analyzer! 🚀
        
        - Upload your exported chat file (.txt format).
        - Get insights into your chat, including message statistics, timelines, activity maps, and sentiment analysis.
        """
    )
    st.image("https://upload.wikimedia.org/wikipedia/commons/6/6b/WhatsApp.svg", width=200)

elif page == "Analyze Chat":
    # Chat Analysis Page
    st.title("Analyze Your WhatsApp Chat")
    uploaded_file = st.sidebar.file_uploader("Choose a file", type=["txt"])

    if uploaded_file is not None:
        # Read file
        bytes_data = uploaded_file.getvalue()
        data = bytes_data.decode("utf-8")
        df = preprocess(data)

        # Ensure the 'message' column is treated as strings
        df["message"] = df["user_message"].astype(str)

        # Top Statistics
        st.header("Top Statistics")
        total_messages = len(df)
        total_words = df["message"].apply(lambda x: len(x.split())).sum()
        media_messages = df["message"].str.contains("<Media omitted>").sum()
        links_shared = df["message"].str.contains("http").sum()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Messages", total_messages)
        col2.metric("Total Words", total_words)
        col3.metric("Media Messages", media_messages)
        col4.metric("Links Shared", links_shared)

        # Monthly Timeline
        st.subheader("Monthly Timeline")
        df["month_year"] = df["date"].dt.to_period("M")
        monthly_timeline = df.groupby("month_year").count()["message"]
        fig, ax = plt.subplots()
        ax.plot(monthly_timeline.index.astype(str), monthly_timeline.values, marker="o", color="blue")
        plt.xticks(rotation="vertical")
        plt.title("Monthly Timeline")
        plt.xlabel("Month-Year")
        plt.ylabel("Message Count")
        st.pyplot(fig)

        # Daily Timeline
        st.subheader("Daily Timeline")
        df["only_date"] = df["date"].dt.date
        daily_timeline = df.groupby("only_date").count()["message"]
        fig, ax = plt.subplots()
        ax.plot(daily_timeline.index, daily_timeline.values, marker="o", color="green")
        plt.xticks(rotation="vertical")
        plt.title("Daily Timeline")
        plt.xlabel("Date")
        plt.ylabel("Message Count")
        st.pyplot(fig)

        # Activity Map
        st.subheader("Activity Map")
        st.write("**Most Busy Day:**")
        busy_day = df["date"].dt.day_name().value_counts()
        st.bar_chart(busy_day)

        st.write("**Most Busy Month:**")
        busy_month = df["date"].dt.month_name().value_counts()
        st.bar_chart(busy_month)

        # Most Used Words
        st.subheader("Most Used Words")
        common_words = get_most_used_words(df["message"])
        for word, count in common_words:
            st.write(f"**{word}**: {count} times")

        # Word Cloud
        st.subheader("Word Cloud")
        text = " ".join(df["message"])
        wordcloud = WordCloud(width=800, height=400, background_color="white").generate(text)
        fig, ax = plt.subplots()
        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)

        # Sentiment and Emotion Analysis
        st.subheader("Sentiment and Emotion Analysis")
        chat_type, sentiment_score, emotion = analyze_sentiment(df["message"])
        col1, col2, col3 = st.columns(3)
        col1.metric("Chat Sentiment Type", chat_type)
        col2.metric("Sentiment Score", f"{sentiment_score:.2f}")
        col3.metric("Emotion", emotion)

        # Final Report
        st.header("Final Report")
        st.write(f"The overall sentiment of this chat is categorized as: **{chat_type}**.")
        st.write(f"The chat's predominant emotion is: **{emotion}**.")
