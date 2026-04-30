//! Format aggregated editor issues as a markdown report. Written to
//! `editor_report.md` in the project directory at aggregation time so
//! the editor has something human-readable to scan after a run.

use crate::editor::aggregator::AggregatedIssue;
use crate::types::{ParagraphId, Severity};

/// Render the aggregated issues as markdown. Groups by severity,
/// shows agreement counts, and lists the first few paragraph IDs
/// each issue touches. When `paragraph_index` is Some, paragraph IDs
/// are rendered as 0-based story-order indices; otherwise as raw IDs.
pub fn render_report(
    issues: &[AggregatedIssue],
    paragraph_index: Option<&[ParagraphId]>,
) -> String {
    if issues.is_empty() {
        return "# Editor Report\n\nNo issues flagged.\n".to_string();
    }

    let structural: Vec<&AggregatedIssue> =
        issues.iter().filter(|i| i.is_structural).collect();
    let prose: Vec<&AggregatedIssue> =
        issues.iter().filter(|i| !i.is_structural).collect();

    let mut out = String::new();
    out.push_str("# Editor Report\n\n");
    out.push_str(&format!(
        "Total issues flagged: **{}** ({} structural, {} prose)\n\n",
        issues.len(),
        structural.len(),
        prose.len()
    ));

    if !structural.is_empty() {
        out.push_str("## Structural issues\n\n");
        for issue in &structural {
            render_issue(&mut out, issue, paragraph_index);
        }
    }

    if !prose.is_empty() {
        out.push_str("## Prose issues\n\n");
        for issue in &prose {
            render_issue(&mut out, issue, paragraph_index);
        }
    }

    out
}

fn render_issue(
    out: &mut String,
    issue: &AggregatedIssue,
    paragraph_index: Option<&[ParagraphId]>,
) {
    let severity_tag = match issue.severity {
        Severity::Critical => "[CRITICAL]",
        Severity::Major => "[major]",
        Severity::Minor => "[minor]",
    };

    let paragraphs_label = format_paragraph_refs(&issue.paragraphs, paragraph_index);

    out.push_str(&format!(
        "### {} {}\n\n",
        severity_tag,
        truncate(&issue.description, 140)
    ));
    out.push_str(&format!(
        "- **Paragraphs:** {}\n",
        if paragraphs_label.is_empty() {
            "none".to_string()
        } else {
            paragraphs_label
        }
    ));
    out.push_str(&format!(
        "- **Agreement:** {} reader{}\n",
        issue.agreement_count,
        if issue.agreement_count == 1 { "" } else { "s" }
    ));
    out.push_str(&format!(
        "- **Detail:** {}\n\n",
        issue.description
    ));
}

fn format_paragraph_refs(
    pids: &[ParagraphId],
    paragraph_index: Option<&[ParagraphId]>,
) -> String {
    let max_shown = 8;
    let shown: Vec<String> = pids
        .iter()
        .take(max_shown)
        .map(|pid| {
            if let Some(idx_list) = paragraph_index {
                if let Some(i) = idx_list.iter().position(|p| p.0 == pid.0) {
                    return format!("P{}", i);
                }
            }
            short_id(&pid.0)
        })
        .collect();
    let mut label = shown.join(", ");
    if pids.len() > max_shown {
        label.push_str(&format!(" (+{} more)", pids.len() - max_shown));
    }
    label
}

fn short_id(id: &str) -> String {
    id.chars().take(8).collect()
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let taken: String = s.chars().take(max - 1).collect();
        format!("{}\u{2026}", taken)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::IssueId;

    fn make_issue(description: &str, structural: bool, severity: Severity) -> AggregatedIssue {
        AggregatedIssue {
            id: IssueId::new(),
            paragraphs: vec![ParagraphId("abc".into())],
            severity,
            description: description.to_string(),
            agreement_count: 1,
            is_structural: structural,
        }
    }

    #[test]
    fn empty_report() {
        let report = render_report(&[], None);
        assert!(report.contains("No issues"));
    }

    #[test]
    fn structural_and_prose_split() {
        let issues = vec![
            make_issue("Structural thing.", true, Severity::Critical),
            make_issue("Prose thing.", false, Severity::Minor),
        ];
        let report = render_report(&issues, None);
        assert!(report.contains("Structural issues"));
        assert!(report.contains("Prose issues"));
        assert!(report.contains("[CRITICAL]"));
        assert!(report.contains("[minor]"));
    }
}
