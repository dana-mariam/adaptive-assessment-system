
from flask import Flask, render_template, request
import pandas as pd
import random
import torch
from recbole.quick_start import load_data_and_model

app = Flask(__name__)

# =========================
# تحميل الأسئلة
# =========================

questions = pd.read_csv("questions_with_difficulty.csv")

# =========================
# تحميل مودل GRU4Rec
# =========================

config, model, dataset, train_data, valid_data, test_data = load_data_and_model(
    model_file='saved/GRU4Rec-May-02-2026_15-19-23.pth'
)

model.eval()

# =========================
# أول سؤال
# =========================

current_question = questions.sample(1).iloc[0]

# =========================
# مستوى الطالب
# =========================

student_level = "medium"

# =========================
# تاريخ الطالب
# =========================

student_history = []

# =========================
# عدد الإجابات
# =========================

correct_count = 0
wrong_count = 0

# =========================
# اختيار سؤال ذكي (Fallback)
# =========================

def get_next_question(current_tags, level):

    global student_history

    filtered_questions = questions[
        (questions['difficulty'] == level) &
        (
            questions['tags']
            .astype(str)
            .str.contains(
                str(current_tags).split()[0],
                na=False
            )
        )
    ]

    # منع التكرار
    filtered_questions = filtered_questions[
        ~filtered_questions['question_id'].isin(student_history)
    ]

    # إذا فاضي
    if filtered_questions.empty:

        filtered_questions = questions[
            questions['difficulty'] == level
        ]

        filtered_questions = filtered_questions[
            ~filtered_questions['question_id'].isin(student_history)
        ]

    # إذا ما ضل شيء
    if filtered_questions.empty:
        filtered_questions = questions

    return filtered_questions.sample(1).iloc[0]

# =========================
# AI Prediction باستخدام GRU4Rec
# =========================

def predict_next_question():

    global student_history

    try:

        # إذا ما فيه تاريخ
        if len(student_history) == 0:
            return None

        # آخر سؤال
        last_question = student_history[-1]

        # التأكد أنه موجود بالمودل
        if str(last_question) not in dataset.field2id_token[dataset.iid_field]:
            return None

        # تحويله لـ internal id
        item_internal_id = dataset.token2id(
            dataset.iid_field,
            str(last_question)
        )

        # sequence tensor
        item_seq_tensor = torch.tensor(
            [[item_internal_id]]
        )

        item_seq_len = torch.tensor([1])

        interaction = {
            'item_id_list': item_seq_tensor,
            'item_length': item_seq_len
        }

        # prediction
        scores = model.full_sort_predict(interaction)

        # أعلى التوصيات
        topk = torch.topk(scores, 20)

        recommended_ids = topk.indices.tolist()

        predicted_questions = []

        for idx in recommended_ids:

            item_token = dataset.id2token(
                dataset.iid_field,
                int(idx)
            )

            if str(item_token).isdigit():

                qid = int(item_token)

                # منع التكرار
                if qid not in student_history:
                    predicted_questions.append(qid)

        # إذا ما فيه نتائج
        if len(predicted_questions) == 0:
            return None

        predicted_qid = predicted_questions[0]

        result = questions[
            questions['question_id'] == predicted_qid
        ]

        if result.empty:
            return None

        return result.iloc[0]

    except Exception as e:

        print("Prediction Error:", e)

        return None

# =========================
# الصفحة الرئيسية
# =========================

@app.route('/', methods=['GET', 'POST'])
def home():

    global current_question
    global student_level
    global correct_count
    global wrong_count
    global student_history

    feedback = None

    if request.method == 'POST':

        user_answer = int(request.form['answer'])

        correct_answer = int(
            current_question['correct_answer']
        )

        current_tags = current_question['tags']

        current_question_id = int(
            current_question['question_id']
        )

        # =========================
        # حفظ السؤال بالسجل
        # =========================

        student_history.append(current_question_id)

        # =========================
        # فحص الإجابة
        # =========================

        if user_answer == correct_answer:

            feedback = "Correct ✅"

            correct_count += 1

            # رفع المستوى
            if student_level == "easy":
                student_level = "medium"

            elif student_level == "medium":
                student_level = "hard"

        else:

            feedback = "Wrong ❌"

            wrong_count += 1

            # تنزيل المستوى
            if student_level == "hard":
                student_level = "medium"

            elif student_level == "medium":
                student_level = "easy"

        # =========================
        # AI Prediction
        # =========================

        ai_question = predict_next_question()

        # إذا AI نجح
        if ai_question is not None:

            current_question = ai_question

        # fallback
        else:

            current_question = get_next_question(
                current_tags,
                student_level
            )

    # =========================
    # حساب الدقة
    # =========================

    total_answers = correct_count + wrong_count

    if total_answers > 0:

        accuracy = round(
            (correct_count / total_answers) * 100,
            2
        )

    else:

        accuracy = 0

    return render_template(
        'index.html',
        question=current_question,
        feedback=feedback,
        level=student_level,
        accuracy=accuracy,
        solved=len(student_history),
        correct=correct_count,
        wrong=wrong_count
    )

# =========================
# تشغيل التطبيق
# =========================

if __name__ == "__main__":
    app.run(debug=True, port=5001)


