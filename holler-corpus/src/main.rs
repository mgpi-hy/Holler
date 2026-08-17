use std::path::PathBuf;

use chrono::Utc;
use clap::{Parser, Subcommand, ValueEnum};
use holler_common::types::*;

use holler_corpus::chunker::ChunkerConfig;
use holler_corpus::ingest::{
    Ingestor, detect_format, directory::DirectoryIngestor, gutenberg::GutenbergIngestor,
    make_corpus_id, plain_text::PlainTextIngestor,
};
use holler_corpus::store::CorpusStore;

#[derive(Parser)]
#[command(name = "holler-corpus", about = "Corpus ingestion and management")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Ingest a file or directory into the corpus.
    Ingest {
        /// Path to file or directory to ingest.
        path: PathBuf,

        /// Author name.
        #[arg(long)]
        author: String,

        /// Work title.
        #[arg(long)]
        work: String,

        /// Ingest format. Auto-detected if not specified.
        #[arg(long, value_enum)]
        format: Option<CliFormat>,

        /// Source URL (optional).
        #[arg(long)]
        source_url: Option<String>,

        /// License string (default: "unknown").
        #[arg(long, default_value = "unknown")]
        license: String,

        /// Explicit rights basis used by HOOT policy checks. No value is
        /// inferred from the free-form license label.
        #[arg(long, value_enum, default_value = "unknown")]
        rights_basis: CliRightsBasis,

        /// URL for the license or other rights evidence.
        #[arg(long)]
        license_url: Option<String>,

        /// Whether redistribution is explicitly allowed by the supplied basis.
        #[arg(long)]
        redistribution_allowed: Option<bool>,

        /// Whether commercial use is explicitly allowed by the supplied basis.
        #[arg(long)]
        commercial_use_allowed: Option<bool>,

        /// Jurisdiction relevant to a statutory-exception assertion.
        #[arg(long)]
        rights_jurisdiction: Option<String>,

        /// Path or identifier for evidence supporting the rights assertion.
        #[arg(long)]
        rights_evidence: Option<String>,

        /// Maximum words per paragraph chunk (splits long paragraphs at sentence boundaries).
        #[arg(long, default_value_t = 1000)]
        max_words: usize,

        /// Minimum words per paragraph (shorter chunks merge with predecessor).
        #[arg(long, default_value_t = 10)]
        min_words: usize,

        /// Corpus storage directory.
        #[arg(long, default_value = "./corpus")]
        corpus_dir: PathBuf,
    },

    /// List all ingested corpus entries.
    List {
        /// Corpus storage directory.
        #[arg(long, default_value = "./corpus")]
        corpus_dir: PathBuf,
    },

    /// Export all paragraphs to a JSON file for Python tools.
    Export {
        /// Output JSON file path.
        output: PathBuf,

        /// Corpus storage directory.
        #[arg(long, default_value = "./corpus")]
        corpus_dir: PathBuf,
    },

    /// Export versioned, provenance-complete JSONL for HOOT.
    ExportManifest {
        /// Output JSONL file path.
        output: PathBuf,

        /// Corpus storage directory.
        #[arg(long, default_value = "./corpus")]
        corpus_dir: PathBuf,
    },

    /// Export both the legacy analysis JSON and provenance-complete HOOT JSONL.
    ExportBundle {
        /// Legacy [{id,text}] JSON used by existing analysis tools.
        legacy_output: PathBuf,

        /// Versioned provenance-complete JSONL used for splitting and mirrors.
        manifest_output: PathBuf,

        /// Corpus storage directory.
        #[arg(long, default_value = "./corpus")]
        corpus_dir: PathBuf,
    },
}

#[derive(Clone, ValueEnum)]
enum CliFormat {
    Plain,
    Gutenberg,
    Directory,
}

#[derive(Clone, ValueEnum)]
enum CliRightsBasis {
    PublicDomain,
    Licensed,
    UserOwned,
    StatutoryException,
    Unknown,
}

impl From<CliRightsBasis> for RightsBasis {
    fn from(value: CliRightsBasis) -> Self {
        match value {
            CliRightsBasis::PublicDomain => Self::PublicDomain,
            CliRightsBasis::Licensed => Self::Licensed,
            CliRightsBasis::UserOwned => Self::UserOwned,
            CliRightsBasis::StatutoryException => Self::StatutoryException,
            CliRightsBasis::Unknown => Self::Unknown,
        }
    }
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive(tracing::Level::INFO.into()),
        )
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Ingest {
            path,
            author,
            work,
            format,
            source_url,
            license,
            rights_basis,
            license_url,
            redistribution_allowed,
            commercial_use_allowed,
            rights_jurisdiction,
            rights_evidence,
            corpus_dir,
            max_words,
            min_words,
        } => {
            let chunker_config = ChunkerConfig {
                min_words,
                max_words,
                ..Default::default()
            };
            let store = CorpusStore::new(&corpus_dir);

            // Determine format.
            let ingest_format = match &format {
                Some(CliFormat::Plain) => IngestFormat::PlainText,
                Some(CliFormat::Gutenberg) => IngestFormat::Gutenberg,
                Some(CliFormat::Directory) => IngestFormat::RawDirectory,
                None => detect_format(&path),
            };

            let paragraphs = match &ingest_format {
                IngestFormat::Gutenberg => GutenbergIngestor
                    .ingest(&path, &author, &work, &chunker_config)
                    .unwrap_or_else(|e| {
                        eprintln!("Error ingesting {}: {}", path.display(), e);
                        std::process::exit(1);
                    }),
                IngestFormat::RawDirectory => DirectoryIngestor
                    .ingest(&path, &author, &work, &chunker_config)
                    .unwrap_or_else(|e| {
                        eprintln!("Error ingesting {}: {}", path.display(), e);
                        std::process::exit(1);
                    }),
                _ => PlainTextIngestor
                    .ingest(&path, &author, &work, &chunker_config)
                    .unwrap_or_else(|e| {
                        eprintln!("Error ingesting {}: {}", path.display(), e);
                        std::process::exit(1);
                    }),
            };

            let n = paragraphs.len();

            for paragraph in &paragraphs {
                if store.has_hash(&paragraph.text_hash).unwrap_or(false) {
                    tracing::warn!(
                        paragraph_id = %paragraph.id,
                        text_hash = %paragraph.text_hash,
                        "duplicate paragraph content already exists in corpus"
                    );
                }
            }

            let entry = CorpusEntry {
                id: make_corpus_id(&author, &work),
                author: author.clone(),
                work: work.clone(),
                source: CorpusSource {
                    path: path.display().to_string(),
                    url: source_url,
                    license,
                    rights: RightsMetadata {
                        basis: rights_basis.into(),
                        license_id: None,
                        license_url,
                        redistribution_allowed,
                        commercial_use_allowed,
                        jurisdiction: rights_jurisdiction,
                        evidence_reference: rights_evidence,
                    },
                    date_ingested: Utc::now(),
                    format: ingest_format,
                },
                paragraphs: paragraphs.iter().map(|p| p.id.clone()).collect(),
            };

            store.save_entry(&entry, &paragraphs).unwrap_or_else(|e| {
                eprintln!("Error saving to corpus: {}", e);
                std::process::exit(1);
            });

            println!("Ingested {} paragraphs from '{}' by {}", n, work, author);
        }

        Commands::List { corpus_dir } => {
            let store = CorpusStore::new(&corpus_dir);
            let entries = store.list_entries().unwrap_or_else(|e| {
                eprintln!("Error listing corpus: {}", e);
                std::process::exit(1);
            });

            if entries.is_empty() {
                println!("No corpus entries found in {}", corpus_dir.display());
            } else {
                println!("{} entries:", entries.len());
                for entry in &entries {
                    println!(
                        "  [{}] '{}' by {} — {} paragraphs",
                        entry.id,
                        entry.work,
                        entry.author,
                        entry.paragraphs.len()
                    );
                }
            }
        }

        Commands::Export { output, corpus_dir } => {
            let store = CorpusStore::new(&corpus_dir);
            let count = store.export_json(&output).unwrap_or_else(|e| {
                eprintln!("Error exporting: {}", e);
                std::process::exit(1);
            });
            println!("Exported {} paragraphs to {}", count, output.display());
        }

        Commands::ExportManifest { output, corpus_dir } => {
            let store = CorpusStore::new(&corpus_dir);
            let count = store.export_manifest_jsonl(&output).unwrap_or_else(|e| {
                eprintln!("Error exporting manifest: {}", e);
                std::process::exit(1);
            });
            println!(
                "Exported {} provenance records to {}",
                count,
                output.display()
            );
        }

        Commands::ExportBundle {
            legacy_output,
            manifest_output,
            corpus_dir,
        } => {
            let store = CorpusStore::new(&corpus_dir);
            let manifest_count = store
                .export_manifest_jsonl(&manifest_output)
                .unwrap_or_else(|e| {
                    eprintln!("Error exporting provenance manifest: {}", e);
                    std::process::exit(1);
                });
            let legacy_count = store.export_json(&legacy_output).unwrap_or_else(|e| {
                eprintln!("Error exporting legacy analysis JSON: {}", e);
                std::process::exit(1);
            });
            if manifest_count != legacy_count {
                eprintln!(
                    "Error: export count mismatch (manifest {}, legacy {})",
                    manifest_count, legacy_count
                );
                std::process::exit(1);
            }
            println!(
                "Exported {} paragraphs to {} and {}",
                manifest_count,
                legacy_output.display(),
                manifest_output.display()
            );
        }
    }
}
