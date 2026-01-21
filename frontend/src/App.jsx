import React, { useState, useEffect } from 'react';
import { Camera, Users, AlertCircle, Eye, TrendingUp, Clock, Activity, Smile, Frown, Angry, Meh } from 'lucide-react';

const Dashboard = () => {
    const [stats, setStats] = useState({
        total_students: 0,
        present_students: 0,
        sleeping_students: 0,
        unknown_faces: 0,
        attention_rate: 100.0,
        emotions: {}
    });
    const [currentFrame, setCurrentFrame] = useState(null);
    const [isMonitoring, setIsMonitoring] = useState(false);
    const [ws, setWs] = useState(null);
    const [connectionStatus, setConnectionStatus] = useState('disconnected');

    const API_URL = 'http://localhost:8001';
    const WS_URL = 'ws://localhost:8001/ws';

    useEffect(() => {
        const connectWebSocket = () => {
            const websocket = new WebSocket(WS_URL);

            websocket.onopen = () => {
                console.log('WebSocket Connected');
                setConnectionStatus('connected');
            };

            websocket.onmessage = (event) => {
                const data = JSON.parse(event.data);
                setStats(data.statistics);
                if (data.frame) {
                    setCurrentFrame(`data:image/jpeg;base64,${data.frame}`);
                }
            };

            websocket.onerror = (error) => {
                console.error('WebSocket error:', error);
                setConnectionStatus('error');
            };

            websocket.onclose = () => {
                console.log('WebSocket Disconnected');
                setConnectionStatus('disconnected');
                setTimeout(connectWebSocket, 3000);
            };

            setWs(websocket);
        };

        connectWebSocket();

        return () => {
            if (ws) {
                ws.close();
            }
        };
    }, []);

    const toggleMonitoring = async () => {
        const endpoint = isMonitoring ? '/api/stop' : '/api/start';
        try {
            const response = await fetch(`${API_URL}${endpoint}`, {
                method: 'POST'
            });
            const data = await response.json();
            setIsMonitoring(!isMonitoring);
        } catch (error) {
            console.error('Error toggling monitoring:', error);
            alert('Failed to connect to backend. Make sure main.py is running on port 8000');
        }
    };

    const styles = {
        container: {
            minHeight: '100vh',
            background: 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
            fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif'
        },
        header: {
            background: 'rgba(255, 255, 255, 0.95)',
            backdropFilter: 'blur(10px)',
            boxShadow: '0 4px 6px rgba(0,0,0,0.1)',
            padding: '20px 40px',
            marginBottom: '30px'
        },
        headerContent: {
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            maxWidth: '1400px',
            margin: '0 auto'
        },
        logo: {
            display: 'flex',
            alignItems: 'center',
            gap: '15px'
        },
        logoIcon: {
            background: 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
            padding: '12px',
            borderRadius: '12px'
        },
        title: {
            fontSize: '28px',
            fontWeight: 'bold',
            color: '#1a202c',
            margin: 0
        },
        subtitle: {
            fontSize: '14px',
            color: '#718096',
            margin: '4px 0 0 0'
        },
        button: {
            padding: '12px 28px',
            borderRadius: '10px',
            border: 'none',
            fontWeight: '600',
            fontSize: '15px',
            cursor: 'pointer',
            transition: 'all 0.3s ease',
            boxShadow: '0 4px 12px rgba(0,0,0,0.15)'
        },
        buttonStart: {
            background: 'linear-gradient(135deg, #10b981 0%, #059669 100%)',
            color: 'white'
        },
        buttonStop: {
            background: 'linear-gradient(135deg, #ef4444 0%, #dc2626 100%)',
            color: 'white'
        },
        mainContent: {
            maxWidth: '1400px',
            margin: '0 auto',
            padding: '0 40px 40px'
        },
        statsGrid: {
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))',
            gap: '20px',
            marginBottom: '30px'
        },
        statCard: {
            background: 'white',
            borderRadius: '16px',
            padding: '24px',
            boxShadow: '0 10px 30px rgba(0,0,0,0.1)',
            transition: 'transform 0.3s ease',
            cursor: 'pointer'
        },
        statHeader: {
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'flex-start'
        },
        statTitle: {
            fontSize: '14px',
            color: '#718096',
            fontWeight: '500',
            marginBottom: '8px'
        },
        statValue: {
            fontSize: '36px',
            fontWeight: 'bold',
            margin: '8px 0'
        },
        statSubtext: {
            fontSize: '12px',
            color: '#a0aec0',
            marginTop: '4px'
        },
        iconCircle: {
            padding: '12px',
            borderRadius: '12px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center'
        },
        contentGrid: {
            display: 'grid',
            gridTemplateColumns: '2fr 1fr',
            gap: '20px'
        },
        videoCard: {
            background: 'white',
            borderRadius: '16px',
            overflow: 'hidden',
            boxShadow: '0 10px 30px rgba(0,0,0,0.1)'
        },
        videoHeader: {
            background: 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
            padding: '20px 24px',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center'
        },
        videoTitle: {
            fontSize: '20px',
            fontWeight: '600',
            color: 'white',
            display: 'flex',
            alignItems: 'center',
            gap: '10px',
            margin: 0
        },
        liveIndicator: {
            display: 'flex',
            alignItems: 'center',
            gap: '8px'
        },
        liveDot: {
            width: '10px',
            height: '10px',
            background: '#ef4444',
            borderRadius: '50%',
            animation: 'pulse 2s infinite'
        },
        liveText: {
            color: 'white',
            fontSize: '14px',
            fontWeight: '600'
        },
        videoContent: {
            padding: '20px'
        },
        videoFrame: {
            position: 'relative',
            background: '#1a202c',
            borderRadius: '12px',
            overflow: 'hidden',
            aspectRatio: '16/9',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center'
        },
        videoImage: {
            width: '100%',
            height: '100%',
            objectFit: 'contain'
        },
        videoPlaceholder: {
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            color: '#718096',
            textAlign: 'center'
        },
        videoStats: {
            display: 'grid',
            gridTemplateColumns: '1fr 1fr 1fr',
            gap: '12px',
            marginTop: '20px'
        },
        videoStatBox: {
            padding: '16px',
            borderRadius: '10px',
            border: '2px solid'
        },
        sidePanel: {
            display: 'flex',
            flexDirection: 'column',
            gap: '20px'
        },
        alertCard: {
            background: 'white',
            borderRadius: '16px',
            padding: '24px',
            boxShadow: '0 10px 30px rgba(0,0,0,0.1)'
        },
        alertTitle: {
            fontSize: '18px',
            fontWeight: '600',
            color: '#1a202c',
            marginBottom: '16px',
            display: 'flex',
            alignItems: 'center',
            gap: '8px'
        },
        alert: {
            padding: '14px',
            borderRadius: '8px',
            borderLeft: '4px solid',
            marginBottom: '12px'
        },
        emotionCard: {
            background: 'white',
            borderRadius: '16px',
            padding: '24px',
            boxShadow: '0 10px 30px rgba(0,0,0,0.1)'
        },
        emotionBar: {
            marginBottom: '12px'
        },
        emotionLabel: {
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            marginBottom: '6px',
            fontSize: '14px',
            fontWeight: '500'
        },
        emotionProgress: {
            width: '100%',
            height: '8px',
            background: '#e5e7eb',
            borderRadius: '10px',
            overflow: 'hidden'
        },
        emotionFill: {
            height: '100%',
            borderRadius: '10px',
            transition: 'width 0.3s ease'
        },
        sessionCard: {
            background: 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
            borderRadius: '16px',
            padding: '24px',
            color: 'white',
            boxShadow: '0 10px 30px rgba(0,0,0,0.2)'
        },
        progressBar: {
            width: '100%',
            height: '12px',
            background: 'rgba(255,255,255,0.2)',
            borderRadius: '10px',
            overflow: 'hidden',
            marginTop: '8px'
        },
        progressFill: {
            height: '100%',
            background: 'white',
            borderRadius: '10px',
            transition: 'width 0.5s ease'
        },
        connectionBadge: {
            position: 'fixed',
            bottom: '20px',
            right: '20px',
            padding: '10px 20px',
            borderRadius: '20px',
            fontWeight: '600',
            fontSize: '12px',
            boxShadow: '0 4px 12px rgba(0,0,0,0.15)'
        }
    };

    const StatCard = ({ title, value, icon: Icon, color, subtext }) => {
        const [isHovered, setIsHovered] = useState(false);

        return (
            <div
                style={{
                    ...styles.statCard,
                    borderLeft: `4px solid ${color}`,
                    transform: isHovered ? 'translateY(-5px)' : 'translateY(0)'
                }}
                onMouseEnter={() => setIsHovered(true)}
                onMouseLeave={() => setIsHovered(false)}
            >
                <div style={styles.statHeader}>
                    <div>
                        <p style={styles.statTitle}>{title}</p>
                        <p style={{ ...styles.statValue, color }}>{value}</p>
                        {subtext && <p style={styles.statSubtext}>{subtext}</p>}
                    </div>
                    <div style={{ ...styles.iconCircle, background: `${color}20` }}>
                        <Icon size={32} color={color} />
                    </div>
                </div>
            </div>
        );
    };

    const EmotionChart = () => {
        const emotionColors = {
            'Happy': '#10b981',
            'Sad': '#3b82f6',
            'Angry': '#ef4444',
            'Neutral': '#6b7280',
            'Surprise': '#f59e0b',
            'Fear': '#8b5cf6',
            'Disgust': '#ec4899'
        };

        const emotionIcons = {
            'Happy': '😊',
            'Sad': '😢',
            'Angry': '😠',
            'Neutral': '😐',
            'Surprise': '😲',
            'Fear': '😨',
            'Disgust': '🤢'
        };

        const totalEmotions = Object.values(stats.emotions || {}).reduce((a, b) => a + b, 0);

        return (
            <div style={styles.emotionCard}>
                <h3 style={styles.alertTitle}>
                    <Smile color="#f59e0b" size={20} />
                    Emotional State
                </h3>
                {totalEmotions === 0 ? (
                    <p style={{ color: '#718096', fontSize: '14px', textAlign: 'center', padding: '20px 0' }}>
                        No emotion data yet. Start monitoring to see emotions.
                    </p>
                ) : (
                    Object.entries(stats.emotions || {}).map(([emotion, count]) => {
                        const percentage = (count / totalEmotions) * 100;
                        return (
                            <div key={emotion} style={styles.emotionBar}>
                                <div style={styles.emotionLabel}>
                                    <span style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                                        <span style={{ fontSize: '18px' }}>{emotionIcons[emotion] || '😐'}</span>
                                        {emotion}
                                    </span>
                                    <span style={{ color: emotionColors[emotion] || '#6b7280', fontWeight: 'bold' }}>
                                        {count} ({Math.round(percentage)}%)
                                    </span>
                                </div>
                                <div style={styles.emotionProgress}>
                                    <div
                                        style={{
                                            ...styles.emotionFill,
                                            width: `${percentage}%`,
                                            background: emotionColors[emotion] || '#6b7280'
                                        }}
                                    />
                                </div>
                            </div>
                        );
                    })
                )}
            </div>
        );
    };

    const connectionColors = {
        connected: '#10b981',
        disconnected: '#ef4444',
        error: '#f59e0b'
    };

    return (
        <div style={styles.container}>
            <style>{`
        @keyframes pulse {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.5; }
        }
        @media (max-width: 968px) {
          .content-grid { grid-template-columns: 1fr !important; }
        }
      `}</style>

            {/* Header */}
            <div style={styles.header}>
                <div style={styles.headerContent}>
                    <div style={styles.logo}>
                        <div style={styles.logoIcon}>
                            <Camera color="white" size={28} />
                        </div>
                        <div>
                            <h1 style={styles.title}>Smart Classroom Monitor</h1>
                            <p style={styles.subtitle}>Real-time Student Behavior Analysis</p>
                        </div>
                    </div>
                    <button
                        onClick={toggleMonitoring}
                        style={{
                            ...styles.button,
                            ...(isMonitoring ? styles.buttonStop : styles.buttonStart)
                        }}
                        onMouseOver={(e) => e.target.style.transform = 'scale(1.05)'}
                        onMouseOut={(e) => e.target.style.transform = 'scale(1)'}
                    >
                        {isMonitoring ? '⏸ Stop Monitoring' : '▶ Start Monitoring'}
                    </button>
                </div>
            </div>

            <div style={styles.mainContent}>
                {/* Statistics Grid */}
                <div style={styles.statsGrid}>
                    <StatCard
                        title="Total Students"
                        value={stats.total_students}
                        icon={Users}
                        color="#3b82f6"
                        subtext="Registered in system"
                    />
                    <StatCard
                        title="Present Now"
                        value={stats.present_students}
                        icon={Activity}
                        color="#10b981"
                        subtext="Currently detected"
                    />
                    <StatCard
                        title="Sleeping"
                        value={stats.sleeping_students}
                        icon={Eye}
                        color="#ef4444"
                        subtext="Need attention"
                    />
                    <StatCard
                        title="Attention Rate"
                        value={`${stats.attention_rate}%`}
                        icon={TrendingUp}
                        color="#8b5cf6"
                        subtext="Class engagement"
                    />
                </div>

                {/* Main Content */}
                <div style={styles.contentGrid} className="content-grid">
                    {/* Live Feed */}
                    <div style={styles.videoCard}>
                        <div style={styles.videoHeader}>
                            <h2 style={styles.videoTitle}>
                                <Camera size={24} />
                                Live Camera Feed
                            </h2>
                            {isMonitoring && (
                                <div style={styles.liveIndicator}>
                                    <div style={styles.liveDot}></div>
                                    <span style={styles.liveText}>LIVE</span>
                                </div>
                            )}
                        </div>
                        <div style={styles.videoContent}>
                            <div style={styles.videoFrame}>
                                {currentFrame ? (
                                    <img src={currentFrame} alt="Live feed" style={styles.videoImage} />
                                ) : (
                                    <div style={styles.videoPlaceholder}>
                                        <Camera size={64} />
                                        <p style={{ marginTop: '16px', fontSize: '18px' }}>No video feed</p>
                                        <p style={{ fontSize: '14px', marginTop: '8px' }}>
                                            Click "Start Monitoring" to begin
                                        </p>
                                    </div>
                                )}
                            </div>
                            <div style={styles.videoStats}>
                                <div style={{ ...styles.videoStatBox, borderColor: '#10b981', background: '#ecfdf5' }}>
                                    <p style={{ color: '#10b981', fontWeight: '600', fontSize: '13px' }}>Recognized</p>
                                    <p style={{ fontSize: '28px', fontWeight: 'bold', color: '#059669', margin: '4px 0 0 0' }}>
                                        {stats.present_students - stats.unknown_faces}
                                    </p>
                                </div>
                                <div style={{ ...styles.videoStatBox, borderColor: '#ef4444', background: '#fef2f2' }}>
                                    <p style={{ color: '#ef4444', fontWeight: '600', fontSize: '13px' }}>Sleeping</p>
                                    <p style={{ fontSize: '28px', fontWeight: 'bold', color: '#dc2626', margin: '4px 0 0 0' }}>
                                        {stats.sleeping_students}
                                    </p>
                                </div>
                                <div style={{ ...styles.videoStatBox, borderColor: '#f59e0b', background: '#fffbeb' }}>
                                    <p style={{ color: '#f59e0b', fontWeight: '600', fontSize: '13px' }}>Unknown</p>
                                    <p style={{ fontSize: '28px', fontWeight: 'bold', color: '#d97706', margin: '4px 0 0 0' }}>
                                        {stats.unknown_faces}
                                    </p>
                                </div>
                            </div>
                        </div>
                    </div>

                    {/* Side Panel */}
                    <div style={styles.sidePanel}>
                        {/* Alerts */}
                        <div style={styles.alertCard}>
                            <h3 style={styles.alertTitle}>
                                <AlertCircle color="#ef4444" size={20} />
                                Active Alerts
                            </h3>
                            {stats.sleeping_students > 0 && (
                                <div style={{ ...styles.alert, borderLeftColor: '#ef4444', background: '#fef2f2' }}>
                                    <p style={{ color: '#dc2626', fontWeight: '600', fontSize: '14px', margin: 0 }}>
                                        {stats.sleeping_students} student{stats.sleeping_students > 1 ? 's' : ''} sleeping
                                    </p>
                                    <p style={{ color: '#ef4444', fontSize: '12px', marginTop: '4px' }}>
                                        Immediate attention needed
                                    </p>
                                </div>
                            )}
                            {stats.unknown_faces > 0 && (
                                <div style={{ ...styles.alert, borderLeftColor: '#f59e0b', background: '#fffbeb' }}>
                                    <p style={{ color: '#d97706', fontWeight: '600', fontSize: '14px', margin: 0 }}>
                                        {stats.unknown_faces} unregistered face{stats.unknown_faces > 1 ? 's' : ''}
                                    </p>
                                    <p style={{ color: '#f59e0b', fontSize: '12px', marginTop: '4px' }}>
                                        Verification required
                                    </p>
                                </div>
                            )}
                            {stats.sleeping_students === 0 && stats.unknown_faces === 0 && (
                                <div style={{ ...styles.alert, borderLeftColor: '#10b981', background: '#ecfdf5' }}>
                                    <p style={{ color: '#059669', fontWeight: '600', fontSize: '14px', margin: 0 }}>
                                        All clear ✓
                                    </p>
                                    <p style={{ color: '#10b981', fontSize: '12px', marginTop: '4px' }}>
                                        No alerts at this time
                                    </p>
                                </div>
                            )}
                        </div>

                        {/* Emotion Chart */}
                        <EmotionChart />

                        {/* Session Info */}
                        <div style={styles.sessionCard}>
                            <h3 style={{ ...styles.alertTitle, color: 'white', marginBottom: '20px' }}>
                                <Clock size={20} />
                                Session Info
                            </h3>
                            <div>
                                <p style={{ fontSize: '13px', color: 'rgba(255,255,255,0.8)', marginBottom: '4px' }}>
                                    Status
                                </p>
                                <p style={{ fontSize: '22px', fontWeight: 'bold', margin: 0 }}>
                                    {isMonitoring ? 'Active Monitoring' : 'Standby'}
                                </p>
                            </div>
                            <div style={{ marginTop: '20px' }}>
                                <p style={{ fontSize: '13px', color: 'rgba(255,255,255,0.8)', marginBottom: '4px' }}>
                                    Engagement Level
                                </p>
                                <div style={styles.progressBar}>
                                    <div style={{ ...styles.progressFill, width: `${stats.attention_rate}%` }}></div>
                                </div>
                                <p style={{ textAlign: 'right', fontSize: '14px', fontWeight: '600', marginTop: '8px' }}>
                                    {stats.attention_rate}%
                                </p>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            {/* Connection Status Badge */}
            <div style={{
                ...styles.connectionBadge,
                background: connectionColors[connectionStatus],
                color: 'white'
            }}>
                ● {connectionStatus.toUpperCase()}
            </div>
        </div>
    );
};

export default Dashboard;