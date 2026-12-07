/**
 * Per-project settings for the project assistant. Everything else under
 * src/lib/project-guide and src/components/project-guide is shared verbatim
 * across FleetFlow, GraphGuard and Sentinance.
 */
export const ASSISTANT_CONFIG = {
  homeProject: "sentinance",
  projectName: "Sentinance",
  ownerName: "Rahul Khanke",
  contactLine: "email rahulkhanke786@gmail.com or message him at linkedin.com/in/rahulkhanke.",
  theme: "sentinance",
  launcherLabel: "Ask Sentinance",
  eyebrow: "Project guide",
  title: "Ask about Sentinance",
  subtitle: "Cited answers from the repo docs.",
  greeting:
    "Ask me how Sentinance turns exchange data into cited market signals, how its agent and retrieval are tested, or about Rahul. I only answer from the project docs and his profile, and every answer links its sources.",
  placeholder: "Ask anything about Sentinance…",
  suggestions: [
    "How do prices flow from Kafka to PostgreSQL?",
    "Why LangGraph for the research agent?",
    "How is the Qdrant retrieval evaluated?",
    "What is Rahul's experience and background?",
  ],
  /** Routes where the floating launcher would cover task UI. */
  hiddenPaths: [] as string[],
} as const;
