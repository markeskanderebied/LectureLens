# frontend/dashboard.py
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import time
import uuid





# --- CONFIGURATION ---
API_URL = "http://127.0.0.1:8081"
st.set_page_config(page_title="Smart Lecture Monitor", layout="wide")


# --- AUTH FUNCTION ---
def check_password():
    """Returns `True` if the user had a correct password."""

    def password_entered():
        """Checks whether a password entered by the user is correct."""
        if st.session_state["username"] in ["admin", "dr_ahmed"] and st.session_state["password"] == "admin123":
            st.session_state["password_correct"] = True
            del st.session_state["password"]  # Check password, then delete it
        else:
            st.session_state["password_correct"] = False

    if "password_correct" not in st.session_state:
        # First run, show inputs
        st.text_input("Username", key="username")
        st.text_input("Password", type="password", on_change=password_entered, key="password")
        return False
    elif not st.session_state["password_correct"]:
        # Password incorrect, show inputs + error
        st.text_input("Username", key="username")
        st.text_input("Password", type="password", on_change=password_entered, key="password")
        st.error("😕 User not known or password incorrect")
        return False
    else:
        # Password correct
        return True

if check_password():

    # --- SIDEBAR NAVIGATION ---
    st.sidebar.title("🎓 Smart Classroom")
    # In the Sidebar `page = ...` line, add "📋 Attendance Sheets"
   
    page = st.sidebar.radio("Navigate", [
    "🏠 Lobby (Start)", 
    "📡 Live Monitor", 
    "📈 Lecture Insights", 
    "📚 Course Trends",  # <--- NEW PAGE
    "📊 Student Reports", 
    "📋 Attendance Sheets"
    ])
    
    # ==========================================
    # 1. LOBBY (START SESSION)
    # ==========================================
    if page == "🏠 Lobby (Start)":
        st.title("🏠 Lecture Lobby")
    
        # Fetch Dropdown Options
        try:
            opt_res = requests.get(f"{API_URL}/setup/options", timeout=1)
            options = opt_res.json() if opt_res.status_code == 200 else {}
            courses = options.get('courses', ["CSE401 - AI"])
            profs = options.get('professors', ["Dr. Smith"])
        except:
            courses, profs = ["Backend Offline"], ["Backend Offline"]

        col1, col2 = st.columns(2)
    
        with col1:
            with st.form("start_session"):
                st.subheader("Start New Class")
                c_name = st.selectbox("Course", courses)
                p_name = st.selectbox("Professor", profs)
                topic = st.text_input("Topic", "Lecture 1")
                room_id = st.selectbox("Select Classroom", ["Room_101", "Room_102", "Lab_A"])
            
                if st.form_submit_button("🚀 Start Monitoring"):
                    try:
                        res = requests.post(f"{API_URL}/lectures/start", json={
                            "course_name": c_name, "professor_name": p_name, "topic": topic, "room_id": room_id
                        })
                        if res.status_code == 200:
                            lid = res.json()['id']
                            st.session_state['active_lid'] = lid
                            st.session_state['active_course'] = c_name
                            st.success(f"Started Session #{lid}")
                            time.sleep(1)
                    except Exception as e:
                        st.error(f"Error: {e}")

               

        with col2:
            st.subheader("System Status")
            lid = st.session_state.get('active_lid')
            if lid:
                st.success("🟢 Monitoring Active")
                st.metric("Lecture ID", lid)
                st.write(f"**Course:** {st.session_state.get('active_course')}")
            else:
                st.warning("🔴 System Idle")

            if st.button("🛑 End Current Session"):
                requests.post(f"{API_URL}/lectures/{lid}/end")
                st.session_state['active_lid'] = None
                st.success("Session Ended.")
                st.rerun()


    # ==========================================
    # 2. LIVE MONITOR
    # ==========================================
    elif page == "📡 Live Monitor":
        st.title("📡 Real-Time Analytics")
    
        lid = st.session_state.get('active_lid')
    
        if not lid:
            st.warning("⚠️ No Active Lecture. Go to the Lobby to start one.")
        else:
            st.info(f"Tracking Lecture ID: {lid}")
            live_container = st.empty()
        
            while True:
                # Check if user switched tabs (Break loop)
                # Streamlit re-runs script on tab change, so this logic is handled implicitly
            
                with live_container.container():
                    try:
                        # A. LIVE STATS
                        stats = requests.get(f"{API_URL}/lectures/{lid}/stats", timeout=1).json()
                    
                        k1, k2, k3 = st.columns(3)
                        k1.metric("Present", stats.get('total_present', 0))
                        k2.metric("Sleeping", stats.get('current_sleeping', 0), delta_color="inverse")
                        k3.metric("Status", "Live", delta="OK")
                    
                        st.markdown("---")
                    
                        # B. CHARTS
                        c1, c2 = st.columns(2)
                    
                        # Pie Chart
                        pie_data = requests.get(f"{API_URL}/lectures/{lid}/chart-data", timeout=1).json()
                        emotions = pie_data.get('emotions', {})
                    
                        with c1:
                            st.subheader("Emotion Distribution")
                            if emotions:
                                df = pd.DataFrame(list(emotions.items()), columns=['Emo', 'Count'])
                                fig = px.pie(df, values='Count', names='Emo', hole=0.4)
                                st.plotly_chart(fig, use_container_width=True, key=f"p_{uuid.uuid4()}")
                            else:
                                st.info("Waiting for data...")

                        # Line Chart
                        hist_data = requests.get(f"{API_URL}/lectures/{lid}/history", timeout=1).json()
                    
                        with c2:
                            st.subheader("Sleep Trend")
                            if hist_data:
                                df_h = pd.DataFrame(hist_data).set_index("time")
                                st.line_chart(df_h['sleeping'])
                            else:
                                st.info("Waiting for data...")
                            
                    except Exception as e:
                        # st.error(f"Syncing... {e}") # Hide error to avoid flickering
                        pass
            
                time.sleep(1)

    # ==========================================
    # 3. REPORTS
    # ==========================================
    # ==========================================
    # 3. REPORTS (FIXED)
    # ==========================================
    elif page == "📊 Student Reports":
        st.title("📊 Student Performance Reports")
    
        col1, col2 = st.columns([1, 3])
    
        with col1:
            st.subheader("Select Student")
            # 1. Fetch Students who actually have logs
            try:
                # We ask the backend for ALL unique student_ids that have been logged
                res = requests.get(f"{API_URL}/stats/active-students")
                if res.status_code == 200:
                    active_students = res.json() # List like ["Ahmed", "Sara", "Unknown"]
                
                    # Filter out 'Unknown' if you want
                    active_students = [s for s in active_students if s != "Unknown"]
                
                    if active_students:
                        selected_student = st.radio("Students found in logs:", active_students)
                    else:
                        st.warning("No attendance data recorded yet.")
                        selected_student = None
                else:
                    st.error("Could not fetch student list.")
                    selected_student = None
            except Exception as e:
                st.error(f"Connection Error: {e}")
                selected_student = None

        with col2:
            if selected_student:
                st.subheader(f"Report for: {selected_student}")
            
                if st.button("Generate Report", type="primary"):
                    try:
                        # 2. Get Report using the NAME directly
                        rep_res = requests.get(f"{API_URL}/students/{selected_student}/report")
                    
                        if rep_res.status_code == 200:
                            rep = rep_res.json()
                        
                            # A. Score Cards
                            m1, m2, m3 = st.columns(3)
                            m1.metric("Attention Score", f"{rep['attention_score']}%")
                            m2.metric("Lectures Attended", rep['total_lectures_attended'])
                            m3.metric("Sleep Incidents", rep.get('total_sleep_events', 0))
                        
                            st.divider()
                        
                            # B. Charts
                            c1, c2 = st.columns(2)
                        
                            with c1:
                                st.write("**Emotional Profile**")
                                emo_profile = rep['emotion_profile']
                                if emo_profile:
                                    df_emo = pd.DataFrame(list(emo_profile.items()), columns=['Emotion', 'Count'])
                                    fig = px.bar(df_emo, x='Emotion', y='Count', color='Emotion')
                                    st.plotly_chart(fig, use_container_width=True)
                                else:
                                    st.info("No emotion data.")
                                
                            with c2:
                                st.write("**Attendance History**")
                                # We can add a simple timeline here later
                                st.info("Detailed timeline coming soon.")
                            
                        else:
                            st.error("No data found for this student.")
                    except Exception as e:
                        st.error(f"Error generating report: {e}")
        # ... inside the "Student Reports" section, AFTER showing the metrics ...

        st.divider()
                        
        # --- AI SECTION ---
        st.subheader("🤖 AI Academic Advisor")
                        
        col_ai_1, col_ai_2 = st.columns([1, 3])
                        
        with col_ai_1:
            if st.button("✨ Generate AI Analysis"):
                with st.spinner("Consulting AI Advisor..."):
                    try:
                        ai_res = requests.post(f"{API_URL}/students/{selected_student}/generate-ai-report")
                        if ai_res.status_code == 200:
                            report_text = ai_res.json()["summary"]
                            st.session_state['ai_report_text'] = report_text
                        else:
                            st.error("AI Service Unavailable")
                    except:
                        st.error("Connection Failed")

        with col_ai_2:
            if 'ai_report_text' in st.session_state:
                st.info(st.session_state['ai_report_text'])
                                
                # --- PDF DOWNLOAD ---
                if st.button("📄 Generate Official PDF"):
                    with st.spinner("Rendering PDF..."):
                        # We pass the AI text as a query param so it gets included
                        # (In production, you'd save it to DB, but this works for demo)
                        summary = st.session_state['ai_report_text']
                                        
                        # Encode summary to be URL-safe
                        import urllib.parse
                        safe_summary = urllib.parse.quote(summary)
                                        
                        res = requests.get(f"{API_URL}/students/{selected_student}/download-pdf?ai_summary={safe_summary}")
                                        
                        if res.status_code == 200:
                            st.download_button(
                                label="📥 Click to Download PDF",
                                data=res.content,
                                file_name=f"EJUST_Report_{selected_student}.pdf",
                                mime="application/pdf"
                            )
                        else:
                            st.error("Failed to generate PDF.")
        







    # ==========================================
    # 4. ATTENDANCE SHEETS (EXPORT)
    # ==========================================
    elif page == "📋 Attendance Sheets":
        st.title("📋 Class Attendance Sheets")
    
        # 1. Select a Lecture to Export
        # We get a list of ALL past lectures
        try:
            # We need a new tiny endpoint or just query distinct lectures. 
            # For now, let's just ask the user for an ID or use the Active one.
            # Ideally: Fetch list of {id, course_name, date} from backend.
        
            lid_input = st.number_input("Enter Lecture ID to Export", min_value=1, step=1)
        
            if st.button("Load Sheet"):
                res = requests.get(f"{API_URL}/lectures/{lid_input}/attendance-sheet")
            
                if res.status_code == 200:
                    data = res.json()
                
                    if data:
                        st.success(f"Loaded {len(data)} records for Lecture #{lid_input}")
                    
                        # 2. Display as Table
                        df = pd.DataFrame(data)
                    
                        # Reorder columns for neatness
                        df = df[["Student ID", "Status", "Attention %", "Arrival Time", "Sleep Events"]]
                    
                        st.dataframe(df, use_container_width=True)
                    
                        # 3. DOWNLOAD BUTTON (The most important feature for Doctors!)
                        csv = df.to_csv(index=False).encode('utf-8')
                    
                        st.download_button(
                            label="📥 Download Attendance CSV",
                            data=csv,
                            file_name=f"attendance_lecture_{lid_input}.csv",
                            mime="text/csv",
                        )
                    else:
                        st.warning("No attendance records found for this lecture.")
                else:
                    st.error("Error fetching data.")
                
        except Exception as e:
            st.error(f"Connection Error: {e}")

    # ... inside sidebar options ...

    # ==========================================
    # 5. LECTURE INSIGHTS (NEW)
    # ==========================================
    elif page == "📈 Lecture Insights":
        st.title("📈 Post-Lecture Analysis")
        st.markdown("Analyze how student engagement changed throughout a specific lecture.")

        # 1. Select Lecture
        # (In a real app, you'd fetch the list from DB. For now, type ID)
        lid = st.number_input("Enter Lecture ID to Analyze", min_value=1, step=1, value=1)
    
        if st.button("Analyze Timeline"):
            try:
                res = requests.get(f"{API_URL}/lectures/{lid}/timeline")
            
                if res.status_code == 200:
                    data = res.json()
                
                    if data:
                        df = pd.DataFrame(data)
                    
                        # 2. THE BIG CHART
                        st.subheader("Attention Timeline")
                    
                        # Create a smooth line chart
                        fig = px.line(df, x="time", y="attention_score", 
                                      title="Class Attention Score Over Time",
                                      labels={"attention_score": "Engagement %", "time": "Time"},
                                      markers=True)
                    
                        # Add a "Danger Zone" (Red line at 50%)
                        fig.add_hline(y=50, line_dash="dash", line_color="red", annotation_text="Critical Threshold")
                    
                        # Color logic: Green line if high, Red line if low? 
                        # Plotly handles this better with 'area' charts, but line is fine for now.
                        fig.update_traces(line_color='#00CC96', line_width=3)
                    
                        st.plotly_chart(fig, use_container_width=True)
                    
                        # 3. AUTOMATED INSIGHTS (The "Smart" part)
                        # Find the minute with the lowest score
                        min_row = df.loc[df['attention_score'].idxmin()]
                        lowest_score = min_row['attention_score']
                        lowest_time = min_row['time']
                    
                        st.info(f"💡 **Insight:** The lowest engagement was **{lowest_score}%** at **{lowest_time}**. Consider reviewing the topic discussed at that moment.")
                    
                        # Show raw data below if they want to dig in
                        with st.expander("View Raw Minute-by-Minute Data"):
                            st.dataframe(df)
                        
                    else:
                        st.warning("No data found for this lecture.")
                else:
                    st.error("Error fetching timeline.")
                
            except Exception as e:
                st.error(f"Connection Error: {e}")



    # ==========================================
    # 6. COURSE TRENDS (NEW)
    # ==========================================
    elif page == "📚 Course Trends":
        st.title("📚 Course-Level Analytics")
        st.markdown("Analyze performance trends across the entire semester.")

        # 1. Select Course
        try:
            # Re-use the setup options endpoint to get course list
            opt_res = requests.get(f"{API_URL}/setup/options").json()
            courses = opt_res.get('courses', [])
        except:
            courses = []

        if courses:
            selected_course = st.selectbox("Select Course to Analyze", courses)
        
            if st.button("Generate Trend Analysis"):
                try:
                    res = requests.get(f"{API_URL}/courses/{selected_course}/analytics")
                
                    if res.status_code == 200:
                        data = res.json()
                    
                        if data:
                            df = pd.DataFrame(data)
                        
                            # --- KEY METRICS ---
                            # Calculate semester averages
                            avg_att = int(df['attention_score'].mean())
                            avg_count = int(df['student_count'].mean())
                            total_lecs = len(df)
                        
                            m1, m2, m3 = st.columns(3)
                            m1.metric("Semester Avg Attention", f"{avg_att}%")
                            m2.metric("Avg Attendance", f"{avg_count} Students")
                            m3.metric("Total Lectures", total_lecs)
                        
                            st.divider()
                        
                            # --- CHART 1: ATTENTION TREND ---
                            st.subheader(f"🧠 Engagement Trend: {selected_course}")
                            # We use 'topic' as the X-axis so it tells a story ("Intro" -> "Advanced")
                            fig1 = px.line(df, x="topic", y="attention_score", 
                                          markers=True,
                                          labels={"attention_score": "Attention %", "topic": "Lecture Topic"})
                        
                            # Add a trendline (Optional visual guide)
                            fig1.update_traces(line_color='#636EFA', line_width=4)
                            fig1.update_layout(yaxis_range=[0, 100]) # Fix Y-axis to 0-100%
                            st.plotly_chart(fig1, use_container_width=True)
                        
                            # --- CHART 2: ATTENDANCE VOLUME ---
                            st.subheader("👥 Attendance Volume")
                            fig2 = px.bar(df, x="topic", y="student_count",
                                         color="student_count",
                                         labels={"student_count": "Students Present"})
                            st.plotly_chart(fig2, use_container_width=True)
                        
                        else:
                            st.warning("No lecture data found for this course yet.")
                    else:
                        st.error("Server Error.")
                except Exception as e:
                    st.error(f"Error: {e}")
        else:
            st.warning("No courses found in database.")