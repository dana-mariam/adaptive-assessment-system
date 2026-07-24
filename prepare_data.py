
import pandas as pd

# =========================
# تحميل ملفات الداتا
# =========================

train_df = pd.read_csv("train.csv")
questions_df = pd.read_csv("questions.csv")

# =========================
# تقليل الحجم للتجربة
# =========================

train_df = train_df.head(1000000)

# =========================
# تجهيز interaction data
# =========================

inter_df = train_df[
    ['user_id', 'content_id', 'answered_correctly', 'timestamp']
]

inter_df.columns = [
    'user_id',
    'item_id',
    'rating',
    'timestamp'
]

# حذف القيم غير المعروفة
inter_df = inter_df[inter_df['rating'] != -1]

# ترتيب زمني
inter_df = inter_df.sort_values(
    by=['user_id', 'timestamp']
)

# =========================
# إنشاء difficulty
# =========================

difficulty_df = (
    inter_df
    .groupby('item_id')['rating']
    .mean()
    .reset_index()
)

# كلما قل المعدل زادت الصعوبة
def get_difficulty(score):
    if score >= 0.75:
        return "easy"
    elif score >= 0.45:
        return "medium"
    else:
        return "hard"

difficulty_df['difficulty'] = difficulty_df['rating'].apply(get_difficulty)

# =========================
# دمجها مع questions
# =========================

questions_df = questions_df.merge(
    difficulty_df[['item_id', 'difficulty']],
    left_on='question_id',
    right_on='item_id',
    how='left'
)

questions_df.drop(columns=['item_id'], inplace=True)

# =========================
# حفظ questions الجديد
# =========================

questions_df.to_csv(
    "questions_with_difficulty.csv",
    index=False
)

# =========================
# حفظ recbole inter
# =========================

inter_df.to_csv(
    "dataset/riiid/riiid.inter",
    index=False,
    sep='\t',
    header=[
        'user_id:token',
        'item_id:token',
        'rating:float',
        'timestamp:float'
    ]
)

print("DONE ✅")