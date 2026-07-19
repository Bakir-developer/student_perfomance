from fastapi import FastAPI
import joblib
from pydantic import BaseModel
from pyexpat import features
import uvicorn

app = FastAPI(title="Student Perfomance - Predict math score ")

model = joblib.load('student_per_model_ai30_2.pkl')
scaler = joblib.load('student_per_scaler_ai30_2.pkl')

class StudentData(BaseModel):
    gender: str
    reading_score: int
    writing_score: int
    race_ethnicity: str
    parental_level_of_education: str
    lunch: str
    test_preparation_course: str


@app.post('/predict', response_model=dict)
async def prediction(data: StudentData):
    new_data = data.model_dump()

    new_gender = new_data.pop('gender')
    gender_0_1 = [1 if new_gender == 'male' else 0]

    new_race_ethnicity = new_data.pop('race_ethnicity')
    race_ethnicity_0_1 = [
        1 if new_race_ethnicity == 'group B' else 0,
        1 if new_race_ethnicity == 'group C' else 0,
        1 if new_race_ethnicity == 'group D' else 0,
        1 if new_race_ethnicity == 'group E' else 0,
    ]

    new_parental_level_of_education = new_data.pop('parental_level_of_education')
    parental_level_of_education_0_1 = [
        1 if new_parental_level_of_education == "bachelor's degree" else 0,
        1 if new_parental_level_of_education == "high school" else 0,
        1 if new_parental_level_of_education == "master's degree" else 0,
        1 if new_parental_level_of_education == "some college" else 0,
        1 if new_parental_level_of_education == "some high school" else 0
    ]

    new_lunch = new_data.pop('lunch')
    lunch_0_1 = [1 if new_lunch == 'standard' else 0]

    new_test_preparation_course = new_data.pop('test_preparation_course')
    test_preparation_course_none_0_1 = [1 if new_test_preparation_course == 'none' else 0]

    features = (gender_0_1 + list(new_data.values()) + race_ethnicity_0_1+ parental_level_of_education_0_1 + lunch_0_1 +test_preparation_course_none_0_1)
    scaler_data = scaler.transform([features])
    pred = int(model.predict(scaler_data)[0])
    return {'predict math score': pred}

if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8001)