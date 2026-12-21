from app import app
c=app.test_client()
print("GET / ->", c.get("/").status_code)
q="/predict?gender=1&age=67&hypertension=0&heart_disease=1&ever_married=1&work_type=2&residence_type=1&avg_glucose_level=228.69&bmi=36.6&smoking_status=1"
app.config['PROPAGATE_EXCEPTIONS']=False
r=c.get(q); print("GET /predict (no model.pkl) ->", r.status_code)
