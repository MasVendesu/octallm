//! `octallm` — CLI and OpenAI-compatible HTTP server for the octallm engine.

mod bench;
mod generate;
mod info;
mod logfmt;
mod quantize;
mod serve;
mod util;

use clap::{Parser, Subcommand, ValueEnum};

#[derive(Debug, Parser)]
#[command(
    name = "octallm",
    version,
    about = "octallm: Qwen4-MoE inference engine (CLI + OpenAI-compatible server)"
)]
struct Cli {
    /// Increase log verbosity: -v = debug, -vv = trace.
    #[arg(short, long, global = true, action = clap::ArgAction::Count)]
    verbose: u8,
    /// Log output format.
    #[arg(long, global = true, value_enum, default_value_t = LogFormat::Text)]
    log_format: LogFormat,
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum LogFormat {
    Text,
    Json,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run the OpenAI-compatible HTTP server.
    Serve(serve::ServeArgs),
    /// One-shot CLI generation.
    Generate(generate::GenerateArgs),
    /// Build a quantized cache (`<model>/octallm-cache/`) for a checkpoint.
    Quantize(quantize::QuantizeArgs),
    /// Print model geometry and cache information.
    Info(info::InfoArgs),
    /// Offline throughput benchmark (prefill + batched decode).
    Bench(bench::BenchArgs),
}

fn main() {
    let cli = Cli::parse();
    init_tracing(cli.verbose, cli.log_format);
    let verbose = cli.verbose > 0;

    let result = match &cli.command {
        Command::Serve(args) => serve::run(args, verbose),
        Command::Generate(args) => generate::run(args, verbose),
        Command::Quantize(args) => quantize::run(args, verbose),
        Command::Info(args) => info::run(args),
        Command::Bench(args) => bench::run(args, verbose),
    };

    if let Err(e) = result {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn init_tracing(verbosity: u8, format: LogFormat) {
    use tracing_subscriber::EnvFilter;

    let default = match verbosity {
        0 => "info",
        1 => "debug",
        _ => "trace",
    };
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default));

    match format {
        LogFormat::Text => {
            tracing_subscriber::fmt()
                .with_env_filter(filter)
                .with_target(false)
                .with_writer(std::io::stderr)
                .init();
        }
        LogFormat::Json => {
            tracing_subscriber::fmt()
                .with_env_filter(filter)
                .with_target(false)
                .with_writer(std::io::stderr)
                .event_format(logfmt::JsonEventFormat)
                .init();
        }
    }
}
