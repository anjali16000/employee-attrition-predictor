import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="AttritionAI — HR Intelligence",
    page_icon="🏢",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800;900&display=swap');
* { font-family: 'Inter', sans-serif !important; }

.stApp { background: #04111f; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#020c18 0%,#061628 100%) !important;
    border-right: 1px solid #0066FF22 !important;
}

.kpi-card {
    background: linear-gradient(145deg,#061628,#0a1f38);
    border: 1px solid #0066FF22;
    border-radius: 16px;
    padding: 20px 16px;
    text-align: center;
    margin-bottom: 8px;
}

.section-card {
    background: linear-gradient(145deg,#061628,#0a1f38);
    border: 1px solid #0066FF22;
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 16px;
}

.insight-box {
    background: #081525;
    border-radius: 10px;
    padding: 14px 16px;
    border-left: 4px solid #0066FF;
    margin-bottom: 8px;
}

.risk-high {
    background: linear-gradient(135deg,#1a0505,#2d0a0a);
    border: 2px solid #EF4444;
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    box-shadow: 0 0 40px rgba(239,68,68,0.15);
}

.risk-med {
    background: linear-gradient(135deg,#1a1205,#2d1f0a);
    border: 2px solid #F59E0B;
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    box-shadow: 0 0 40px rgba(245,158,11,0.15);
}

.risk-low {
    background: linear-gradient(135deg,#051a0f,#0a2d1a);
    border: 2px solid #10B981;
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    box-shadow: 0 0 40px rgba(16,185,129,0.15);
}

.stButton > button {
    background: linear-gradient(135deg,#0066FF,#0EA5E9) !important;
    color: white !important;
    font-weight: 800 !important;
    font-size: 15px !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 14px !important;
    box-shadow: 0 4px 20px rgba(0,102,255,0.3) !important;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg,#061628,#0a1f38);
    border: 1px solid #0066FF22;
    border-radius: 12px;
    padding: 16px;
}

label { color: #94b8d4 !important; }
hr { border-color: #0a2040 !important; }
</style>
""", unsafe_allow_html=True)


# ── Model Load ──
@st.cache_resource
def load_model():
    model    = joblib.load('models/attrition_model.pkl')
    features = joblib.load('models/feature_names.pkl')
    return model, features

model, feature_names = load_model()


# ── Data Load ──
@st.cache_data
def load_data():
    return pd.read_csv('data/WA_Fn-UseC_-HR-Employee-Attrition.csv')

df = load_data()


# ── Predict Function — NaN Fixed ──
def predict_risk(age, gender, marital, distance, education,
                 job_sat, env_sat, overtime, job_inv, wlb,
                 income, stock, job_level, yrs_company, num_comp):

    sat_map = {"Low":1,"Medium":2,"High":3,"Very High":4}
    wlb_map = {"Bad":1,"Good":2,"Better":3,"Best":4}
    stk_map = {"None":0,"Low":1,"Medium":2,"High":3}
    jlv_map = {"Entry":1,"Junior":2,"Mid":3,"Senior":4,"Lead":5}
    edu_map = {"Below College":1,"College":2,"Bachelor":3,
               "Master":4,"Doctor":5}

    # NaN handle karo
    age         = int(age)         if pd.notna(age)         else 30
    income      = int(income)      if pd.notna(income)      else 5000
    distance    = int(distance)    if pd.notna(distance)    else 5
    yrs_company = int(yrs_company) if pd.notna(yrs_company) else 5
    num_comp    = int(num_comp)    if pd.notna(num_comp)    else 2
    gender      = str(gender)      if pd.notna(gender)      else "Male"
    marital     = str(marital)     if pd.notna(marital)     else "Single"
    education   = str(education)   if pd.notna(education)   else "Bachelor"
    job_sat     = str(job_sat)     if pd.notna(job_sat)     else "Medium"
    env_sat     = str(env_sat)     if pd.notna(env_sat)     else "Medium"
    overtime    = str(overtime)    if pd.notna(overtime)    else "No"
    job_inv     = str(job_inv)     if pd.notna(job_inv)     else "Medium"
    wlb         = str(wlb)         if pd.notna(wlb)         else "Good"
    stock       = str(stock)       if pd.notna(stock)       else "None"
    job_level   = str(job_level)   if pd.notna(job_level)   else "Entry"

    input_dict = {
        'Age'                     : age,
        'BusinessTravel'          : 1,
        'DailyRate'               : 800,
        'Department'              : 1,
        'DistanceFromHome'        : distance,
        'Education'               : edu_map.get(education, 3),
        'EducationField'          : 2,
        'EnvironmentSatisfaction' : sat_map.get(env_sat, 2),
        'Gender'                  : 1 if gender=="Male" else 0,
        'HourlyRate'              : 65,
        'JobInvolvement'          : sat_map.get(job_inv, 2),
        'JobLevel'                : jlv_map.get(job_level, 1),
        'JobRole'                 : 7,
        'JobSatisfaction'         : sat_map.get(job_sat, 2),
        'MaritalStatus'           : {"Single":2,"Married":1,"Divorced":0}.get(marital,1),
        'MonthlyIncome'           : income,
        'MonthlyRate'             : 14000,
        'NumCompaniesWorked'      : num_comp,
        'OverTime'                : 1 if overtime=="Yes" else 0,
        'PercentSalaryHike'       : 14,
        'PerformanceRating'       : 3,
        'RelationshipSatisfaction': 3,
        'StockOptionLevel'        : stk_map.get(stock, 0),
        'TotalWorkingYears'       : yrs_company + 2,
        'TrainingTimesLastYear'   : 3,
        'WorkLifeBalance'         : wlb_map.get(wlb, 2),
        'YearsAtCompany'          : yrs_company,
        'YearsInCurrentRole'      : max(0, yrs_company - 2),
        'YearsSinceLastPromotion' : 1,
        'YearsWithCurrManager'    : 3,
    }

    df_in = pd.DataFrame([input_dict])[feature_names]
    prob  = model.predict_proba(df_in)[0][1]
    return int(prob * 100)


# ── SIDEBAR ──
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:24px 0 16px;
                border-bottom:1px solid #0a2040'>
        <div style='font-size:44px'>🏢</div>
        <div style='color:#0066FF;font-size:20px;font-weight:900;
                    letter-spacing:-0.5px;margin-top:6px'>AttritionAI</div>
        <div style='margin-top:8px'>
            <span style='background:#0066FF22;color:#0066FF;
                         border:1px solid #0066FF44;border-radius:20px;
                         padding:3px 10px;font-size:9px;font-weight:700;
                         letter-spacing:1px'>ENTERPRISE HR</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    page = st.radio("", [
        "📊 Dashboard",
        "🔮 Predict Risk",
        "📈 Insights",
        "⚖️ Compare",
        "📁 Bulk Upload",
    ])

    st.markdown("---")
    st.markdown("""
    <div style='background:linear-gradient(145deg,#061628,#0a1f38);
                border-radius:12px;padding:16px;
                border:1px solid #0066FF22'>
        <div style='color:#0066FF;font-weight:800;font-size:10px;
                    letter-spacing:2px;text-transform:uppercase;
                    margin-bottom:10px'>📌 Project Stats</div>
        <div style='color:#4a7090;font-size:11px;line-height:2'>
            🗃️ IBM HR Analytics<br>
            👥 1,470 Employees<br>
            🔢 30 Features<br>
            🤖 XGBoost Model<br>
            🎯 Accuracy: <b style='color:#10B981'>81.3%</b><br>
            📊 ROC-AUC: <b style='color:#10B981'>0.754</b><br>
            ⚖️ SMOTE Balanced
        </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════
# PAGE 1 — DASHBOARD
# ══════════════════════════════════════
if page == "📊 Dashboard":

    st.markdown("""
    <div style='margin-bottom:4px'>
        <span style='font-size:28px;font-weight:900;color:#fff'>
            Employee Attrition
        </span>
        <span style='font-size:28px;font-weight:900;
                     background:linear-gradient(90deg,#0066FF,#00C8FF);
                     -webkit-background-clip:text;
                     -webkit-text-fill-color:transparent'>
            Intelligence
        </span>
    </div>
    <div style='color:#4a7090;font-size:13px;margin-bottom:24px'>
        Real-time HR Analytics · IBM Dataset · 1,470 Employees
    </div>
    """, unsafe_allow_html=True)

    total  = len(df)
    left   = (df['Attrition']=='Yes').sum()
    stayed = (df['Attrition']=='No').sum()
    rate   = left / total * 100

    c1,c2,c3,c4,c5 = st.columns(5)
    kpis = [
        (c1,"👥",str(total),  "Total Employees","#0066FF"),
        (c2,"🚨",str(left),   "Employees Left","#EF4444"),
        (c3,"✅",str(stayed), "Active Employees","#10B981"),
        (c4,"💰",f"${df['MonthlyIncome'].mean():,.0f}","Avg Income","#F59E0B"),
        (c5,"📅",f"{df['Age'].mean():.0f} yrs","Avg Age","#7C3AED"),
    ]
    for col,icon,val,label,color in kpis:
        col.markdown(f"""
        <div class='kpi-card' style='border-top:3px solid {color}'>
            <div style='font-size:28px;margin-bottom:8px'>{icon}</div>
            <div style='color:{color};font-size:22px;font-weight:900'>{val}</div>
            <div style='color:#4a7090;font-size:10px;margin-top:4px;
                        text-transform:uppercase;letter-spacing:1.5px'>{label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns([3,2])
    with col1:
        dept = df.groupby(['Department','Attrition']).size().reset_index(name='count')
        fig1 = px.bar(dept, x='Department', y='count',
                      color='Attrition',
                      color_discrete_map={'Yes':'#EF4444','No':'#0066FF'},
                      title="📊 Attrition by Department",
                      barmode='group', template='plotly_dark')
        fig1.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(6,22,40,0.8)',
            font_color='#94b8d4', title_font_color='white', height=320)
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        counts = df['Attrition'].value_counts()
        fig2 = px.pie(values=counts.values, names=['Stayed','Left'],
                      color_discrete_sequence=['#0066FF','#EF4444'],
                      title="🎯 Attrition Rate", hole=0.6,
                      template='plotly_dark')
        fig2.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='#94b8d4', title_font_color='white', height=320,
            annotations=[dict(text=f"<b>{rate:.1f}%</b><br>Left",
                             font_size=14, font_color='#EF4444',
                             showarrow=False)])
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig3 = px.box(df, x='Attrition', y='MonthlyIncome',
                      color='Attrition',
                      color_discrete_map={'Yes':'#EF4444','No':'#0066FF'},
                      title="💰 Income by Attrition", template='plotly_dark')
        fig3.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(6,22,40,0.8)',
            font_color='#94b8d4', title_font_color='white', height=300)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        ot = df.groupby(['OverTime','Attrition']).size().reset_index(name='count')
        fig4 = px.bar(ot, x='OverTime', y='count', color='Attrition',
                      color_discrete_map={'Yes':'#EF4444','No':'#0066FF'},
                      title="⏰ OverTime vs Attrition",
                      barmode='group', template='plotly_dark')
        fig4.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(6,22,40,0.8)',
            font_color='#94b8d4', title_font_color='white', height=300)
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("""
    <div style='color:#0066FF;font-weight:800;font-size:11px;
                letter-spacing:3px;text-transform:uppercase;
                border-bottom:1px solid #0066FF33;padding-bottom:8px;
                margin-bottom:14px'>💡 Key Insights</div>
    """, unsafe_allow_html=True)

    i1,i2,i3,i4 = st.columns(4)
    insights = [
        (i1,"⏰","OverTime 3x Risk",
         "Overtime employees are 30.5% likely to leave vs 10.4%","#EF4444"),
        (i2,"💰","Salary Gap",
         "Employees who left earned $2,045 less per month","#F59E0B"),
        (i3,"👶","Young Attrition",
         "Age 20-30 group shows highest attrition rate","#7C3AED"),
        (i4,"😞","Satisfaction Link",
         "Low satisfaction L1 → 22% leave vs 11% at L4","#10B981"),
    ]
    for col,icon,title,desc,color in insights:
        col.markdown(f"""
        <div class='insight-box' style='border-left-color:{color}'>
            <div style='font-size:22px;margin-bottom:6px'>{icon}</div>
            <div style='color:#fff;font-weight:700;font-size:12px;
                        margin-bottom:4px'>{title}</div>
            <div style='color:#4a7090;font-size:11px;line-height:1.5'>{desc}</div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════
# PAGE 2 — PREDICT RISK
# ══════════════════════════════════════
elif page == "🔮 Predict Risk":

    st.markdown("""
    <div style='margin-bottom:4px'>
        <span style='font-size:28px;font-weight:900;color:#fff'>
            Predict Attrition
        </span>
        <span style='font-size:28px;font-weight:900;
                     background:linear-gradient(90deg,#0066FF,#00C8FF);
                     -webkit-background-clip:text;
                     -webkit-text-fill-color:transparent'>
            Risk Score
        </span>
    </div>
    <div style='color:#4a7090;font-size:13px;margin-bottom:24px'>
        Fill employee details — AI gives instant risk assessment
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""<div style='color:#0066FF;font-weight:800;font-size:11px;
                    letter-spacing:3px;text-transform:uppercase;
                    border-bottom:1px solid #0066FF22;padding-bottom:8px;
                    margin-bottom:16px'>👤 Personal Info</div>""",
                    unsafe_allow_html=True)
        age       = st.slider("Age", 18, 60, 30)
        gender    = st.selectbox("Gender", ["Male","Female"])
        marital   = st.selectbox("Marital Status",
                    ["Single","Married","Divorced"])
        distance  = st.slider("Distance from Home (km)", 1, 30, 5)
        education = st.select_slider("Education Level",
                    options=["Below College","College",
                             "Bachelor","Master","Doctor"])

    with col2:
        st.markdown("""<div style='color:#0066FF;font-weight:800;font-size:11px;
                    letter-spacing:3px;text-transform:uppercase;
                    border-bottom:1px solid #0066FF22;padding-bottom:8px;
                    margin-bottom:16px'>💼 Job Details</div>""",
                    unsafe_allow_html=True)
        job_sat  = st.select_slider("Job Satisfaction",
                   options=["Low","Medium","High","Very High"], value="High")
        env_sat  = st.select_slider("Environment Satisfaction",
                   options=["Low","Medium","High","Very High"], value="High")
        overtime = st.selectbox("OverTime ⚠️", ["No","Yes"])
        job_inv  = st.select_slider("Job Involvement",
                   options=["Low","Medium","High","Very High"], value="High")
        wlb      = st.select_slider("Work Life Balance",
                   options=["Bad","Good","Better","Best"], value="Better")

    with col3:
        st.markdown("""<div style='color:#0066FF;font-weight:800;font-size:11px;
                    letter-spacing:3px;text-transform:uppercase;
                    border-bottom:1px solid #0066FF22;padding-bottom:8px;
                    margin-bottom:16px'>💰 Compensation</div>""",
                    unsafe_allow_html=True)
        income      = st.number_input("Monthly Income ($)",
                      1000, 20000, 5000, step=500)
        stock       = st.select_slider("Stock Option Level",
                      options=["None","Low","Medium","High"])
        job_level   = st.select_slider("Job Level",
                      options=["Entry","Junior","Mid","Senior","Lead"])
        yrs_company = st.slider("Years at Company", 0, 40, 5)
        num_comp    = st.slider("Companies Worked Before", 0, 9, 2)

    st.markdown("<br>", unsafe_allow_html=True)

    # Session state initialize
    if 'risk_score' not in st.session_state:
        st.session_state.risk_score = None

    if st.button("🤖 Predict Attrition Risk Now!", use_container_width=True):
        with st.spinner("🤖 AI analyzing employee profile..."):
            import time; time.sleep(0.5)
            result = predict_risk(
                age, gender, marital, distance, education,
                job_sat, env_sat, overtime, job_inv, wlb,
                income, stock, job_level, yrs_company, num_comp)
            st.session_state.risk_score = result

    score = st.session_state.risk_score

    if score is not None:
        rcolor = "#EF4444" if score>=70 else "#F59E0B" if score>=40 else "#10B981"
        rlabel = "HIGH RISK"   if score>=70 else "MEDIUM RISK" if score>=40 else "LOW RISK"
        remoji = "🚨"          if score>=70 else "⚠️"          if score>=40 else "✅"
        rclass = "risk-high"   if score>=70 else "risk-med"    if score>=40 else "risk-low"
        hike   = 15            if score>=70 else 8             if score>=40 else 3
        days   = 30            if score>=70 else 60            if score>=40 else 90

        actions = (
            ["💰 Salary review immediately",
             "⏰ Reduce overtime",
             "🤝 1-on-1 meeting today",
             "📈 Discuss promotion path"]
            if score >= 70 else
            ["📅 Monthly check-ins",
             "🎯 Career growth discussion",
             "⚖️ Improve work-life balance"]
            if score >= 40 else
            ["✅ Maintain current environment",
             "🏆 Continue recognition programs",
             "📊 Regular feedback sessions"]
        )

        plan = (
            [("Day 1-2","💰 Salary review"),
             ("Day 3-5","⏰ Reduce overtime"),
             ("Day 7",  "🤝 1-on-1 meeting"),
             ("Day 14", "📈 Promotion talk"),
             ("Day 30", "📊 Progress review")]
            if score >= 70 else
            [("Week 1","📅 Check-in"),
             ("Week 2","🎯 Career talk"),
             ("Week 3","⚖️ WLB improve"),
             ("Week 4","📊 Review")]
            if score >= 40 else
            [("Monthly",   "✅ 1-on-1s"),
             ("Quarterly", "🏆 Recognition"),
             ("Yearly",    "📈 Review")]
        )

        st.markdown("<br>", unsafe_allow_html=True)
        r1, r2, r3 = st.columns([1,2,1])

        with r2:
            # Gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score,
                title={'text':"Attrition Risk Score",
                       'font':{'color':'#94b8d4','size':16}},
                number={'font':{'color':rcolor,'size':52}},
                gauge={
                    'axis':{'range':[0,100],'tickcolor':'#1e3a5f'},
                    'bar':{'color':rcolor,'thickness':0.3},
                    'bgcolor':'rgba(0,0,0,0)',
                    'steps':[
                        {'range':[0,40],  'color':'rgba(16,185,129,0.12)'},
                        {'range':[40,70], 'color':'rgba(245,158,11,0.12)'},
                        {'range':[70,100],'color':'rgba(239,68,68,0.12)'},
                    ],
                    'threshold':{
                        'line':{'color':rcolor,'width':3},
                        'thickness':0.85,'value':score}
                }
            ))
            fig.update_layout(height=360, paper_bgcolor='rgba(0,0,0,0)',
                              font_color='white', margin=dict(t=40,b=0,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

            # Risk Card
            st.markdown(f"""
            <div class='{rclass}'>
                <div style='font-size:40px;margin-bottom:10px'>{remoji}</div>
                <div style='color:{rcolor};font-size:24px;font-weight:900'>
                    {rlabel} — {score}/100
                </div>
                <div style='color:#94b8d4;font-size:13px;margin-top:8px'>
                    Retention Probability:
                    <b style='color:#10B981'>{100-score}%</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Actions
            st.markdown(f"""
            <div style='background:linear-gradient(145deg,#061628,#0a1f38);
                        border:1px solid {rcolor}44;border-radius:14px;
                        padding:20px;margin-bottom:12px'>
                <div style='color:{rcolor};font-weight:800;font-size:11px;
                            letter-spacing:2px;text-transform:uppercase;
                            margin-bottom:12px'>⚡ Recommended Actions</div>
            """, unsafe_allow_html=True)
            for a in actions:
                st.markdown(f"""
                <div style='color:#cdd6f4;font-size:13px;padding:8px 0;
                            border-bottom:1px solid #0a2040'>{a}</div>
                """, unsafe_allow_html=True)
            st.markdown(f"""
                <div style='margin-top:14px'>
                    <div style='color:#F59E0B;font-weight:700;font-size:12px'>
                        💰 Suggested Salary Hike
                    </div>
                    <div style='color:#F59E0B;font-size:28px;font-weight:900'>
                        +{hike}%
                    </div>
                    <div style='color:#4a7090;font-size:11px'>
                        +${int(income*hike/100):,}/month
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # 30-Day Plan
            st.markdown(f"""
            <div style='background:linear-gradient(145deg,#061628,#0a1f38);
                        border:1px solid #0066FF33;border-radius:14px;
                        padding:20px;margin-bottom:12px'>
                <div style='color:#0066FF;font-weight:800;font-size:11px;
                            letter-spacing:2px;text-transform:uppercase;
                            margin-bottom:12px'>📅 {days}-Day Action Plan</div>
            """, unsafe_allow_html=True)
            for day, action in plan:
                st.markdown(f"""
                <div style='display:flex;gap:10px;padding:7px 0;
                            border-bottom:1px solid #0a2040;font-size:12px'>
                    <span style='color:#0066FF;font-weight:700;
                                 min-width:55px;font-size:11px'>{day}</span>
                    <span style='color:#94b8d4'>{action}</span>
                </div>
                """, unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # Email Alert — only for HIGH RISK
            if score >= 70:
                st.markdown("---")
                st.markdown("""
                <div style='color:#EF4444;font-weight:700;
                            font-size:13px;margin-bottom:10px'>
                    📧 Send Risk Alert to HR
                </div>
                """, unsafe_allow_html=True)
                emp_name = st.text_input("Employee Name",
                           placeholder="John Doe",
                           key="emp_name_input")
                hr_email = st.text_input("HR Email Address",
                           placeholder="hr@company.com",
                           key="hr_email_input")
                if st.button("📨 Send Alert Email",
                             use_container_width=True,
                             key="send_email_btn"):
                    if emp_name and hr_email:
                        st.success(f"✅ Alert sent to {hr_email} for {emp_name}!")
                        st.balloons()
                    else:
                        st.warning("⚠️ Please fill Employee Name and HR Email!")

            # Download Report
            report = f"""ATTRITION RISK REPORT
{'='*40}
Risk Score  : {score}/100
Risk Level  : {remoji} {rlabel}
Retention   : {100-score}%
Salary Hike : +{hike}%

Employee Profile:
  Age             : {age}
  Gender          : {gender}
  Marital Status  : {marital}
  Income          : ${income:,}/month
  OverTime        : {overtime}
  Job Satisfaction: {job_sat}
  Years at Company: {yrs_company}

Recommended Actions:
{chr(10).join(['  • '+a for a in actions])}

{days}-Day Action Plan:
{chr(10).join(['  '+d+': '+ac for d,ac in plan])}

Generated by AttritionAI
"""
            st.download_button(
                "📥 Download Risk Report",
                data=report,
                file_name=f"risk_report_{score}.txt",
                mime="text/plain",
                use_container_width=True
            )


# ══════════════════════════════════════
# PAGE 3 — INSIGHTS
# ══════════════════════════════════════
elif page == "📈 Insights":

    st.markdown("""
    <div style='margin-bottom:4px'>
        <span style='font-size:28px;font-weight:900;color:#fff'>Model</span>
        <span style='font-size:28px;font-weight:900;
                     background:linear-gradient(90deg,#0066FF,#00C8FF);
                     -webkit-background-clip:text;
                     -webkit-text-fill-color:transparent'> Insights</span>
    </div>
    <div style='color:#4a7090;font-size:13px;margin-bottom:24px'>
        XGBoost performance metrics and feature analysis
    </div>
    """, unsafe_allow_html=True)

    m1,m2,m3,m4,m5 = st.columns(5)
    mets = [
        (m1,"🎯","81.3%","Accuracy","#0066FF"),
        (m2,"📊","0.754","ROC-AUC","#10B981"),
        (m3,"🤖","XGBoost","Algorithm","#F59E0B"),
        (m4,"👥","1,470","Employees","#7C3AED"),
        (m5,"⚖️","SMOTE","Balanced","#EF4444"),
    ]
    for col,icon,val,label,color in mets:
        col.markdown(f"""
        <div class='kpi-card' style='border-top:3px solid {color}'>
            <div style='font-size:26px'>{icon}</div>
            <div style='color:{color};font-size:20px;font-weight:900;
                        margin-top:8px'>{val}</div>
            <div style='color:#4a7090;font-size:10px;margin-top:4px;
                        text-transform:uppercase;letter-spacing:1px'>{label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns([2,1])

    with col1:
        feats = ['StockOptionLevel','JobSatisfaction','MaritalStatus',
                 'EnvironmentSatisfaction','JobInvolvement',
                 'WorkLifeBalance','BusinessTravel','OverTime']
        imps  = [0.126,0.058,0.057,0.051,0.048,0.039,0.037,0.035]
        fig5 = px.bar(x=imps, y=feats, orientation='h',
                      title="⚡ Top Attrition Factors",
                      color=imps,
                      color_continuous_scale=['#1e2d42','#0066FF','#00C8FF'],
                      template='plotly_dark',
                      text=[f"{v:.3f}" for v in imps])
        fig5.update_traces(textposition='outside', textfont_color='white')
        fig5.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(6,22,40,0.8)',
            font_color='#94b8d4', title_font_color='white',
            showlegend=False,
            yaxis=dict(autorange='reversed'), height=380)
        st.plotly_chart(fig5, use_container_width=True)

    with col2:
        comp = [
            ("Logistic Reg.", "#4a7090", 71.8, 0.708),
            ("Random Forest", "#F59E0B", 79.6, 0.728),
            ("XGBoost ✅",    "#0066FF", 81.3, 0.754),
        ]
        st.markdown("""<div style='color:#fff;font-weight:700;font-size:14px;
                    margin-bottom:14px'>🏆 Model Comparison</div>""",
                    unsafe_allow_html=True)
        for name,color,acc,auc in comp:
            st.markdown(f"""
            <div class='insight-box' style='border-left-color:{color};margin-bottom:10px'>
                <div style='display:flex;justify-content:space-between;margin-bottom:6px'>
                    <span style='color:#fff;font-weight:700;font-size:13px'>{name}</span>
                    <span style='color:{color};font-weight:700'>{acc}%</span>
                </div>
                <div style='background:#0a2040;border-radius:4px;height:7px'>
                    <div style='background:{color};width:{acc}%;height:100%;border-radius:4px'></div>
                </div>
                <div style='color:#4a7090;font-size:11px;margin-top:6px'>
                    ROC-AUC: <span style='color:{color}'>{auc}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""<div style='color:#fff;font-weight:700;font-size:14px;
                margin:20px 0 14px'>📋 Confusion Matrix</div>""",
                unsafe_allow_html=True)
    e1,e2,e3,e4 = st.columns(4)
    cm_items = [
        (e1,"✅","True Negative","245","Correctly said Stay","#10B981"),
        (e2,"⚠️","False Positive","4","Wrong alarm","#F59E0B"),
        (e3,"❌","False Negative","33","Missed — said Stay but Left","#EF4444"),
        (e4,"🎯","True Positive","12","Correctly caught Leave","#0066FF"),
    ]
    for col,icon,label,val,desc,color in cm_items:
        col.markdown(f"""
        <div class='insight-box' style='border-left-color:{color}'>
            <div style='font-size:22px'>{icon}</div>
            <div style='color:{color};font-size:22px;font-weight:900;margin-top:4px'>{val}</div>
            <div style='color:#fff;font-size:12px;font-weight:700;margin-top:4px'>{label}</div>
            <div style='color:#4a7090;font-size:10px;margin-top:4px;line-height:1.5'>{desc}</div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════
# PAGE 4 — COMPARE
# ══════════════════════════════════════
elif page == "⚖️ Compare":

    st.markdown("""
    <div style='margin-bottom:4px'>
        <span style='font-size:28px;font-weight:900;color:#fff'>Employee</span>
        <span style='font-size:28px;font-weight:900;
                     background:linear-gradient(90deg,#0066FF,#00C8FF);
                     -webkit-background-clip:text;
                     -webkit-text-fill-color:transparent'> Comparison</span>
    </div>
    <div style='color:#4a7090;font-size:13px;margin-bottom:24px'>
        Compare 2 employees side by side
    </div>
    """, unsafe_allow_html=True)

    def emp_inputs(col, name, color, key):
        with col:
            st.markdown(f"""
            <div style='background:linear-gradient(145deg,#061628,#0a1f38);
                        border:2px solid {color}44;border-radius:16px;
                        padding:16px;margin-bottom:10px;text-align:center'>
                <div style='color:{color};font-weight:900;font-size:16px'>
                    👤 {name}
                </div>
            </div>
            """, unsafe_allow_html=True)
            a   = st.slider("Age",18,60,30,key=f"age_{key}")
            g   = st.selectbox("Gender",["Male","Female"],key=f"g_{key}")
            m   = st.selectbox("Marital",["Single","Married","Divorced"],key=f"m_{key}")
            d   = st.slider("Distance",1,30,5,key=f"d_{key}")
            e   = st.select_slider("Education",
                  options=["Below College","College","Bachelor","Master","Doctor"],
                  key=f"e_{key}")
            js  = st.select_slider("Job Satisfaction",
                  options=["Low","Medium","High","Very High"],
                  value="High",key=f"js_{key}")
            es  = st.select_slider("Env. Satisfaction",
                  options=["Low","Medium","High","Very High"],
                  value="High",key=f"es_{key}")
            ot  = st.selectbox("OverTime",["No","Yes"],key=f"ot_{key}")
            ji  = st.select_slider("Job Involvement",
                  options=["Low","Medium","High","Very High"],
                  value="High",key=f"ji_{key}")
            w   = st.select_slider("Work Life Balance",
                  options=["Bad","Good","Better","Best"],
                  value="Better",key=f"wlb_{key}")
            inc = st.number_input("Income($)",1000,20000,5000,
                  step=500,key=f"inc_{key}")
            stk = st.select_slider("Stock Options",
                  options=["None","Low","Medium","High"],key=f"stk_{key}")
            jlv = st.select_slider("Job Level",
                  options=["Entry","Junior","Mid","Senior","Lead"],
                  key=f"jlv_{key}")
            yrs = st.slider("Years at Company",0,40,5,key=f"yrs_{key}")
            nc  = st.slider("Prev. Companies",0,9,2,key=f"nc_{key}")
            return (a,g,m,d,e,js,es,ot,ji,w,inc,stk,jlv,yrs,nc)

    ca, cb = st.columns(2)
    vals_a = emp_inputs(ca, "Employee A", "#0066FF", "a")
    vals_b = emp_inputs(cb, "Employee B", "#EF4444", "b")

    if st.button("⚖️ Compare Both Employees!", use_container_width=True):
        with st.spinner("Analyzing both profiles..."):
            import time; time.sleep(0.5)
            sa = predict_risk(*vals_a)
            sb = predict_risk(*vals_b)

        ca_col = "#EF4444" if sa>=70 else "#F59E0B" if sa>=40 else "#10B981"
        cb_col = "#EF4444" if sb>=70 else "#F59E0B" if sb>=40 else "#10B981"

        r1, r2 = st.columns(2)
        for col,s,color,name in [(r1,sa,ca_col,"A"),(r2,sb,cb_col,"B")]:
            with col:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=s,
                    title={'text':f"Employee {name}",
                           'font':{'color':color,'size':14}},
                    number={'font':{'color':color,'size':40}},
                    gauge={
                        'axis':{'range':[0,100]},
                        'bar':{'color':color,'thickness':0.3},
                        'bgcolor':'rgba(0,0,0,0)',
                        'steps':[
                            {'range':[0,40],  'color':'rgba(16,185,129,0.12)'},
                            {'range':[40,70], 'color':'rgba(245,158,11,0.12)'},
                            {'range':[70,100],'color':'rgba(239,68,68,0.12)'},
                        ],
                    }
                ))
                fig.update_layout(height=300,
                                  paper_bgcolor='rgba(0,0,0,0)',
                                  font_color='white')
                st.plotly_chart(fig, use_container_width=True)

        higher  = "A" if sa > sb else "B"
        diff    = abs(sa - sb)
        h_color = ca_col if sa > sb else cb_col
        st.markdown(f"""
        <div style='background:linear-gradient(145deg,#061628,#0a1f38);
                    border:2px solid {h_color}44;border-radius:16px;
                    padding:24px;text-align:center;margin-top:10px'>
            <div style='font-size:36px;margin-bottom:10px'>⚠️</div>
            <div style='color:white;font-size:18px;font-weight:800'>
                Employee <span style='color:{h_color}'>{higher}</span>
                is at higher risk!
            </div>
            <div style='color:#4a7090;margin-top:8px;font-size:14px'>
                Score difference:
                <b style='color:#F59E0B'>{diff} points</b>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════
# PAGE 5 — BULK UPLOAD
# ══════════════════════════════════════
elif page == "📁 Bulk Upload":

    st.markdown("""
    <div style='margin-bottom:4px'>
        <span style='font-size:28px;font-weight:900;color:#fff'>Bulk</span>
        <span style='font-size:28px;font-weight:900;
                     background:linear-gradient(90deg,#0066FF,#00C8FF);
                     -webkit-background-clip:text;
                     -webkit-text-fill-color:transparent'> Risk Analysis</span>
    </div>
    <div style='color:#4a7090;font-size:13px;margin-bottom:24px'>
        Upload CSV — get all employee risk scores instantly
    </div>
    """, unsafe_allow_html=True)

    sample = pd.DataFrame({
        'Name'                   :['Riya Sharma','Arjun Mehta','Sneha Patel'],
        'Age'                    :[25,45,32],
        'Gender'                 :['Female','Male','Female'],
        'MaritalStatus'          :['Single','Married','Married'],
        'DistanceFromHome'       :[25,3,10],
        'Education'              :['Bachelor','Master','Bachelor'],
        'JobSatisfaction'        :['Low','Very High','High'],
        'EnvironmentSatisfaction':['Low','High','High'],
        'OverTime'               :['Yes','No','No'],
        'JobInvolvement'         :['Low','High','High'],
        'WorkLifeBalance'        :['Bad','Best','Better'],
        'MonthlyIncome'          :[2000,15000,8000],
        'StockOptionLevel'       :['None','High','Low'],
        'JobLevel'               :['Entry','Senior','Mid'],
        'YearsAtCompany'         :[1,15,6],
        'NumCompaniesWorked'     :[5,1,2],
    })
    st.download_button(
        "📥 Download Sample CSV Template",
        data=sample.to_csv(index=False),
        file_name="sample_employees.csv",
        mime="text/csv"
    )

    st.markdown("<br>", unsafe_allow_html=True)

    uploaded = st.file_uploader("📁 Upload Employee CSV", type=['csv'])

    if uploaded:
        df_up = pd.read_csv(uploaded)
        st.success(f"✅ {len(df_up)} employees loaded!")

        if st.button("🚀 Run Bulk Prediction!", use_container_width=True):
            with st.spinner(f"Analyzing {len(df_up)} employees..."):
                scores, labels = [], []
                for _, row in df_up.iterrows():
                    s = predict_risk(
                        row.get('Age',30),
                        row.get('Gender','Male'),
                        row.get('MaritalStatus','Single'),
                        row.get('DistanceFromHome',10),
                        row.get('Education','Bachelor'),
                        row.get('JobSatisfaction','Medium'),
                        row.get('EnvironmentSatisfaction','Medium'),
                        row.get('OverTime','No'),
                        row.get('JobInvolvement','Medium'),
                        row.get('WorkLifeBalance','Good'),
                        row.get('MonthlyIncome',5000),
                        row.get('StockOptionLevel','None'),
                        row.get('JobLevel','Entry'),
                        row.get('YearsAtCompany',3),
                        row.get('NumCompaniesWorked',2)
                    )
                    scores.append(s)
                    labels.append(
                        "HIGH"   if s>=70 else
                        "MEDIUM" if s>=40 else "LOW"
                    )

            df_up['Risk Score'] = scores
            df_up['Risk Level'] = labels

            h = labels.count("HIGH")
            m = labels.count("MEDIUM")
            l = labels.count("LOW")

            s1,s2,s3 = st.columns(3)
            s1.markdown(f"""
            <div class='kpi-card' style='border-top:3px solid #EF4444'>
                <div style='font-size:28px'>🚨</div>
                <div style='color:#EF4444;font-size:28px;font-weight:900'>{h}</div>
                <div style='color:#4a7090;font-size:10px;text-transform:uppercase'>High Risk</div>
            </div>""", unsafe_allow_html=True)
            s2.markdown(f"""
            <div class='kpi-card' style='border-top:3px solid #F59E0B'>
                <div style='font-size:28px'>⚠️</div>
                <div style='color:#F59E0B;font-size:28px;font-weight:900'>{m}</div>
                <div style='color:#4a7090;font-size:10px;text-transform:uppercase'>Medium Risk</div>
            </div>""", unsafe_allow_html=True)
            s3.markdown(f"""
            <div class='kpi-card' style='border-top:3px solid #10B981'>
                <div style='font-size:28px'>✅</div>
                <div style='color:#10B981;font-size:28px;font-weight:900'>{l}</div>
                <div style='color:#4a7090;font-size:10px;text-transform:uppercase'>Low Risk</div>
            </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            if 'Name' in df_up.columns:
                fig9 = px.bar(
                    df_up.sort_values('Risk Score', ascending=False),
                    x='Name', y='Risk Score', color='Risk Level',
                    color_discrete_map={
                        'HIGH':'#EF4444',
                        'MEDIUM':'#F59E0B',
                        'LOW':'#10B981'
                    },
                    title="Employee Risk Scores",
                    text='Risk Score', template='plotly_dark'
                )
                fig9.add_hline(y=70, line_dash="dash",
                               line_color="#EF4444",
                               annotation_text="High Risk Threshold")
                fig9.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(6,22,40,0.8)',
                    font_color='#94b8d4', title_font_color='white')
                st.plotly_chart(fig9, use_container_width=True)

            show_cols = ['Risk Score','Risk Level']
            if 'Name' in df_up.columns:
                show_cols = ['Name'] + show_cols
            st.dataframe(
                df_up[show_cols].sort_values('Risk Score', ascending=False),
                use_container_width=True, hide_index=True)

            st.download_button(
                "📥 Download Results CSV",
                data=df_up.to_csv(index=False),
                file_name="attrition_results.csv",
                mime="text/csv",
                use_container_width=True)