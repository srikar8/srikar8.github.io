export const profile = {
	name: 'Srikar Madarapu',
	title: 'Full Stack AI Engineer',
	currentRole: 'Forward Deployed Solutions AI Engineer',
	currentOrg: 'Cisco',
	location: 'San Jose, California',
	email: 'srikarmadarapu24@gmail.com',
	phone: '(470) 738-4285',
	linkedin: 'https://www.linkedin.com/in/srikar8',
	github: 'https://github.com/srikar8',
	resume: '/srikar_madarapu_resume.pdf',
	photo: '/srikar.jpg',
	years: '7+',
	summary:
		"I've spent 7+ years building production AI across enterprise, startups, and research — first computer vision, now full-stack LLM agents. I like taking a messy real-world workflow, figuring out which parts actually need a model, and shipping the whole thing: UI, backend, retrieval, tools, evals, and the reliability work that makes it stick.",
	offDuty: ['Photography', 'Road trips', 'Board & card games'],
};

export const metrics = [
	{ value: 85, suffix: '%', label: 'Manual operations removed', note: 'AI procurement platform' },
	{ value: 70, suffix: '%', label: 'Lower AI workflow latency', note: '50s → 15s with semantic filtering' },
	{ value: 60, suffix: '%', label: 'Lower token consumption', note: 'Pattern classification' },
	{ value: 50, suffix: '%', label: 'Faster regression runs', note: '4h → 2h on NX-OS' },
];

export interface GokuForm {
	key: string;
	name: string;
	short: string;
	aura: string;
	img: string;
}

const goku = (key: string, name: string, short: string, aura: string): GokuForm => ({
	key,
	name,
	short,
	aura,
	img: `/sprites/goku/${key}.webp`,
});

export const forms = {
	base: goku('base', 'Base form', 'Base', '#f4f1e8'),
	ssj: goku('ssj', 'Super Saiyan', 'SSJ', '#ffd23f'),
	ssj2: goku('ssj2', 'Super Saiyan 2', 'SSJ2', '#ffe45c'),
	ssj3: goku('ssj3', 'Super Saiyan 3', 'SSJ3', '#ffb81a'),
	ssj4: goku('ssj4', 'Super Saiyan 4', 'SSJ4', '#ff4d5e'),
	ssjb: goku('ssjb', 'Super Saiyan Blue', 'Blue', '#3fd6ff'),
	ultra: goku('ultra', 'Ultra Instinct', 'UI', '#d6dcff'),
};

export interface Upgrade {
	model: string;
	form: GokuForm;
	period: string;
	role: string;
	org: string;
	location: string;
	codename: string;
	changelog: string[];
}

export const upgrades: Upgrade[] = [
	{
		model: '25',
		period: 'Nov 2025 – Present',
		role: 'Forward Deployed Solutions AI Engineer',
		org: 'Ample IT Services · Client: Cisco',
		location: 'Milpitas, CA',
		form: forms.ultra,
		codename: 'Agentic SDLC automation',
		changelog: [
			'Owned full-stack AI applications for NX-OS engineering teams from requirements and system design through implementation, testing, rollout, and user adoption.',
			'Built a CI/CD troubleshooting app and Webex bot integrating GitHub, Jenkins, and internal systems to diagnose blocked pull requests across 40–50 checks.',
			'Developed investigation and remediation agents that correlated logs, test results, and code changes to classify failures and propose fixes with human approval.',
			'Built a Jenkins MCP server for job execution and log retrieval, routing dependency-aware investigations to stage-specific agents using asynchronous diagnostic reports.',
			'Developed Manage Webex, a multi-tenant Webex bot platform with React and TypeScript dashboards for configuration, analytics, response review, and approved-answer reuse.',
			'Built shared agent infrastructure and RAG services with source citations, metadata filtering, and retrieval evaluation across engineering applications.',
			'Reduced AI workflow latency by 70% (50s → 15s) and token consumption by 60% through semantic filtering and pattern classification.',
			'Improved agent reliability with routing regression tests, live-PR validation, evaluation harnesses, Langfuse observability, and escalation when evidence was insufficient.',
			'Reduced regression time by 50% (≈4h → 2h) through regression analysis and workflow optimization.',
			'Partnered across NX-OS, IOS XE, and IOS XR teams to diagnose hidden infrastructure failures and integrate pyATS/Genie checks before and after approved changes.',
		],
	},
	{
		model: '25',
		period: 'Jan 2025 – Nov 2025',
		role: 'Full-Stack AI Engineer',
		org: 'Right Pro Inc',
		location: 'Sunnyvale, CA',
		form: forms.ssjb,
		codename: 'Autonomous procurement',
		changelog: [
			'Led end-to-end development of an AI-powered procurement platform, reducing manual operations by 85%.',
			'Architected agentic AI systems for autonomous multistep planning and execution using structured tool calling, persistent memory, secure action schemas, and policy-based guardrails.',
			'Built production-grade conversational AI with workflow orchestration, state management, prompt engineering, tool-augmented reasoning, and RAG.',
			'Integrated AI agents with REST/GraphQL APIs, databases, document pipelines, and internal services.',
			'Implemented MCP servers and a decorator-based tool registry for automatic API discovery and agent–tool integration.',
			'Built secure autonomous email and document processing agents using Microsoft Graph API and Azure AI Document Intelligence on multi-tenant Azure Blob Storage.',
			'Containerized services with Docker and deployed via Azure DevOps and Argo CD with logging, metrics, and tracing for production SLAs.',
			'Drove 0→1 AI product development, rapidly prototyping and scaling with modern AI coding tools (Cursor, Claude).',
			'Designed evaluation pipelines for LLM output validation using structured output parsing and automated testing.',
			'Ensured security, compliance, and data privacy across AI pipelines, including secrets management and access isolation.',
		],
	},
	{
		model: '23',
		period: 'Aug 2023 – Nov 2024',
		role: 'Computer Vision Research Assistant · Graduate TA',
		org: 'MedIX Lab, DePaul University',
		location: 'Chicago, IL',
		form: forms.ssj4,
		codename: 'Multimodal research',
		changelog: [
			'Implemented a semantic image search pipeline, training OpenAI CLIP from scratch and optimizing FAISS for sub-second retrieval.',
			'Developed a lung-cancer CT multi-classification system, improving diagnostic accuracy by 8%.',
			'Cut model training time by 75% with MLflow tracking, hyperparameter optimization, and efficient pipeline design.',
			'Compared Vision Transformers vs CNNs for medical image classification on limited datasets.',
			'Implemented a parameterized CNN for image color enhancement based on published research (89% similarity to target quality metrics).',
			'As Graduate TA (Apr–Jun 2024), supported 60+ students in data science, machine learning, and image processing.',
		],
	},
	{
		model: '20',
		period: 'Sep 2019 – Dec 2022',
		role: 'AI & Visual Data Analytics Founder',
		org: 'SRP',
		location: 'Bangalore, India',
		form: forms.ssj3,
		codename: 'Data factory',
		changelog: [
			'Established and grew a visual media startup: 20+ projects with 6+ partner companies across India.',
			'Built financial dashboards in Tableau; annotated image/video datasets in CVAT and automated extraction via API.',
			'Implemented ETL pipelines for ML-ready annotations and aerial/360° image and video data warehouses.',
			'Led digital marketing and A/B testing that drove a 20% increase in conversions.',
		],
	},
	{
		model: '19',
		period: 'May 2019 – Aug 2019',
		role: 'Video Analytics Engineer',
		org: 'Origa Labs',
		location: 'Bangalore, India',
		form: forms.ssj2,
		codename: 'Real-time vision',
		changelog: [
			'Designed real-time motion detection for human activity monitoring, enhancing machinery safety alerts by 35%.',
			'Engineered multi-object detection and tracking with Kalman filters and Deep SORT through occlusions.',
			'Optimized edge inference with OpenVINO quantization and pruning for 3× speedup; containerized deployments with Docker.',
		],
	},
	{
		model: '18',
		period: 'May 2018 – Sep 2018',
		role: 'Computer Vision Engineer',
		org: 'Inferigence Quotient LLP',
		location: 'Bangalore, India',
		form: forms.ssj,
		codename: 'Spatial awareness',
		changelog: [
			'Conducted experiments on open-source SLAM systems using camera and IMU data.',
			'Improved indoor localization accuracy by 5% and calibrated cameras for accurate 3D mapping.',
		],
	},
	{
		model: '17',
		period: 'Jul 2017 – Dec 2017',
		role: 'Research Intern',
		org: 'DRDO CAIR',
		location: 'Bangalore, India',
		form: forms.base,
		codename: 'First boot',
		changelog: [
			'Implemented CNN-based monocular depth prediction (78% accuracy).',
			'Integrated depth prediction with SLAM for real-time robotic navigation.',
		],
	},
];

export interface Android {
	id: string;
	name: string;
	origin: string;
	mission: string;
	specs: string[];
	hitl: boolean;
	link?: string;
}

export const androids: Android[] = [
	{
		id: '01',
		name: 'CI Investigator',
		origin: 'Cisco',
		mission:
			"Diagnoses blocked pull requests across 40–50 CI checks — correlating Jenkins logs, test results, and code changes — then proposes a fix and waits for a human to approve it.",
		specs: ['Jenkins MCP', 'Semantic log filtering', 'Langfuse evals'],
		hitl: true,
	},
	{
		id: '02',
		name: 'Manage Webex',
		origin: 'Cisco',
		mission:
			'Multi-tenant Webex bot platform with React/TypeScript dashboards for configuration, analytics, response review, and approved-answer reuse — backed by shared RAG services.',
		specs: ['React', 'TypeScript', 'RAG', 'Citations'],
		hitl: true,
	},
	{
		id: '03',
		name: 'Procurement Agent',
		origin: 'Right Pro',
		mission: 'Plans and runs multistep procurement tasks on its own. Took about 85% of the manual work out of the process.',
		specs: ['Tool calling', 'Persistent memory', 'Policy guardrails'],
		hitl: true,
	},
	{
		id: '04',
		name: 'Inbox & Docs Agent',
		origin: 'Right Pro',
		mission: 'Reads incoming email and documents, pulls out what matters, and files it away — securely, per tenant.',
		specs: ['MS Graph API', 'Azure Doc Intelligence', 'MCP tool registry'],
		hitl: true,
	},
	{
		id: '05',
		name: 'Semantic Seeker',
		origin: 'DePaul MedIX',
		mission: 'Search images with text or another image. CLIP trained from scratch, FAISS for sub-second lookup.',
		specs: ['CLIP', 'FAISS', 'PyTorch'],
		hitl: false,
	},
	{
		id: '06',
		name: 'Safety Tracker',
		origin: 'Origa Labs',
		mission: "Tracks people around industrial machines in real time, and doesn't lose them when they walk behind something.",
		specs: ['Deep SORT', 'Kalman filter', 'OpenVINO edge'],
		hitl: false,
	},
];

export const modules = [
	{
		name: 'Agentic & LLM Systems',
		items: [
			'LLMs',
			'RAG',
			'LangChain',
			'LangGraph',
			'LangSmith',
			'Langfuse',
			'TruLens',
			'CrewAI',
			'OpenAI Agent Builder',
			'ChatKit',
			'Prompt Engineering',
			'FAISS',
			'Pinecone',
			'Milvus',
			'Temporal',
			'Hugging Face',
			'Copilot',
			'Cursor',
			'Claude',
		],
	},
	{
		name: 'Programming & Frameworks',
		items: ['Python', 'TypeScript', 'Node.js', 'FastAPI', 'React', 'PostgreSQL', 'MongoDB', 'Linux', 'REST / GraphQL'],
	},
	{
		name: 'Machine Learning & AI',
		items: [
			'PyTorch',
			'Transformers',
			'CLIP',
			'Vision Transformers',
			'CNNs',
			'YOLO',
			'Segmentation',
			'SLAM',
			'Few-shot Learning',
			'Transfer Learning',
			'Hyperparameter Tuning',
			'Scikit-learn',
			'Pandas',
			'NumPy',
			'JAX',
			'Apache Airflow',
		],
	},
	{
		name: 'MLOps & Deployment',
		items: ['Docker', 'Kubernetes', 'GitHub', 'Jenkins', 'CI/CD', 'Argo CD', 'MLflow', 'Weights & Biases', 'Metaflow', 'ONNX'],
	},
	{
		name: 'Cloud & Enterprise',
		items: ['AWS S3', 'SageMaker', 'Lambda', 'EC2', 'Bedrock', 'Kafka', 'Azure AI Foundry', 'Azure Doc Intelligence', 'Azure Blob', 'Snowflake', 'Databricks'],
	},
];

export interface TrainingPlace {
	key: string;
	name: string;
	short: string;
	mentor: string;
	aura: string;
	img: string;
}

const dojo = (key: string, name: string, short: string, mentor: string, aura: string): TrainingPlace => ({
	key,
	name,
	short,
	mentor,
	aura,
	img: `/sprites/trainers/${key}.webp`,
});

export const trainingPlaces = {
	/** King Kai's planet — advanced Other World training */
	kai: dojo('kai', "King Kai's planet", 'Kai', 'King Kai', '#7cff9a'),
	/** Turtle School / Kame House — foundational training under Master Roshi */
	roshi: dojo('roshi', 'Turtle School', 'Roshi', 'Master Roshi', '#5fd0ff'),
};

export interface Education {
	degree: string;
	school: string;
	period: string;
	model: string;
	location: string;
	place: TrainingPlace;
	codename: string;
	changelog: string[];
}

export const education: Education[] = [
	{
		degree: "Master's in Data Science",
		school: 'DePaul University',
		period: 'Jan 2023 – Nov 2024',
		model: '23',
		location: 'Chicago, IL',
		place: trainingPlaces.kai,
		codename: 'Gravity training',
		changelog: [
			"Completed a Master's in Data Science with a focus on computer vision and multimodal learning.",
			'Built research projects spanning CLIP, medical CT classification, color enhancement, and retrieval systems.',
			'Supported 60+ students as a Graduate TA (Apr–Jun 2024) across data science, ML, and image processing.',
		],
	},
	{
		degree: "Bachelor's in Computer Science",
		school: 'NIIT University',
		period: 'Jul 2014 – May 2018',
		model: '14',
		location: 'Neemrana, India',
		place: trainingPlaces.roshi,
		codename: 'Turtle School basics',
		changelog: [
			'Built the CS foundation: algorithms, systems, and the first computer-vision projects.',
			'Interned at DRDO CAIR during senior year — depth prediction and SLAM for robotics.',
			'Graduated ready to ship real vision systems, not just coursework demos.',
		],
	},
];

/** Unified newest-first journey: work forms + education training places (like college stops on a route). */
export type JourneyStop =
	| { kind: 'work'; data: Upgrade }
	| { kind: 'training'; data: Education };

export const journey: JourneyStop[] = [
	{ kind: 'work', data: upgrades[0] }, // Cisco
	{ kind: 'work', data: upgrades[1] }, // Right Pro
	{ kind: 'work', data: upgrades[2] }, // DePaul MedIX
	{ kind: 'training', data: education[0] }, // DePaul Master's → King Kai
	{ kind: 'work', data: upgrades[3] }, // SRP
	{ kind: 'work', data: upgrades[4] }, // Origa
	{ kind: 'work', data: upgrades[5] }, // Inferigence
	{ kind: 'work', data: upgrades[6] }, // DRDO
	{ kind: 'training', data: education[1] }, // NIIT → Turtle School
];

export const certifications = [
	'AWS Certified Generative AI Developer',
	'AWS Certified AI Practitioner',
	'Oracle Cloud Generative AI Professional',
	'AI Code Review — DeepLearning.AI',
	'AI Agents for Image and Video Generation — DeepLearning.AI',
	'Long-Term Agentic Memory with LangGraph',
	'Building Ambient Agents with LangGraph',
];
