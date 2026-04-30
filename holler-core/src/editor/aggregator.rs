use serde::{Deserialize, Serialize};

use crate::types::{Issue, IssueId, ParagraphId, ReaderFeedback, Severity};

/// An aggregated issue: cross-reader agreement count + merged info.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AggregatedIssue {
    pub id: IssueId,
    pub paragraphs: Vec<ParagraphId>,
    pub severity: Severity,
    pub description: String,
    pub agreement_count: usize,
    pub is_structural: bool,
}

/// Aggregate feedback from multiple test readers.
/// Ranks by cross-reader agreement + severity.
/// Filters "make it more normal" feedback.
/// Prioritizes structural over prose issues.
pub fn aggregate_feedback(feedbacks: &[ReaderFeedback]) -> Vec<AggregatedIssue> {
    if feedbacks.is_empty() {
        return Vec::new();
    }

    // Collect all issues, tagged as structural or prose
    let mut all_issues: Vec<(Issue, bool)> = Vec::new();
    for fb in feedbacks {
        for issue in &fb.structural_issues {
            all_issues.push((issue.clone(), true));
        }
        for issue in &fb.prose_issues {
            all_issues.push((issue.clone(), false));
        }
    }

    // Filter anti-flattening: remove issues that suggest making prose more conventional
    let filtered: Vec<(Issue, bool)> = all_issues
        .into_iter()
        .filter(|(issue, _)| !is_flattening_feedback(&issue.description))
        .collect();

    // Group by paragraph overlap: issues affecting the same paragraphs are likely
    // about the same thing. Use paragraph set as a grouping key.
    let mut groups: Vec<IssueGroup> = Vec::new();

    for (issue, is_structural) in &filtered {
        let mut merged = false;
        for group in &mut groups {
            if paragraphs_overlap(&group.paragraphs, &issue.paragraphs)
                && group.is_structural == *is_structural
            {
                group.agreement_count += 1;
                group.severity = max_severity(&group.severity, &issue.severity);
                // Merge paragraph lists
                for pid in &issue.paragraphs {
                    if !group.paragraphs.contains(pid) {
                        group.paragraphs.push(pid.clone());
                    }
                }
                // Keep the longer description
                if issue.description.len() > group.description.len() {
                    group.description = issue.description.clone();
                }
                merged = true;
                break;
            }
        }

        if !merged {
            groups.push(IssueGroup {
                paragraphs: issue.paragraphs.clone(),
                severity: issue.severity.clone(),
                description: issue.description.clone(),
                agreement_count: 1,
                is_structural: *is_structural,
            });
        }
    }

    // Sort: structural before prose, then by agreement count (desc), then severity (desc)
    groups.sort_by(|a, b| {
        b.is_structural
            .cmp(&a.is_structural)
            .then(b.agreement_count.cmp(&a.agreement_count))
            .then(severity_rank(&b.severity).cmp(&severity_rank(&a.severity)))
    });

    groups
        .into_iter()
        .map(|g| AggregatedIssue {
            id: IssueId::new(),
            paragraphs: g.paragraphs,
            severity: g.severity,
            description: g.description,
            agreement_count: g.agreement_count,
            is_structural: g.is_structural,
        })
        .collect()
}

struct IssueGroup {
    paragraphs: Vec<ParagraphId>,
    severity: Severity,
    description: String,
    agreement_count: usize,
    is_structural: bool,
}

/// Filter out feedback that tries to flatten distinctive prose.
fn is_flattening_feedback(description: &str) -> bool {
    let lower = description.to_lowercase();
    let flattening_phrases = [
        "more conventional",
        "more standard",
        "more accessible",
        "too unusual",
        "too experimental",
        "simplify the",
        "more straightforward",
        "less confusing style",
        "normalize",
        "more readable",
        "tone down",
        "less distinctive",
        "more consistent with genre",
    ];
    flattening_phrases
        .iter()
        .any(|phrase| lower.contains(phrase))
}

fn paragraphs_overlap(a: &[ParagraphId], b: &[ParagraphId]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    a.iter().any(|pid| b.contains(pid))
}

fn max_severity(a: &Severity, b: &Severity) -> Severity {
    if severity_rank(a) >= severity_rank(b) {
        a.clone()
    } else {
        b.clone()
    }
}

fn severity_rank(s: &Severity) -> u8 {
    match s {
        Severity::Minor => 0,
        Severity::Major => 1,
        Severity::Critical => 2,
    }
}
