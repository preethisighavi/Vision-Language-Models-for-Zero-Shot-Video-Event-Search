import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";

import type { GeneratedVideo, SearchResult } from "../api/client";
import { RankChange } from "../components/Compare";
import { ModelSwitch, RerankSwitch, SearchBar, VideoSelect } from "../components/Controls";
import { NavBar } from "../components/NavBar";
import { Player } from "../components/Player";
import { ResultCard } from "../components/ResultCard";
import { GeneratePage } from "../pages/Generate";

const result: SearchResult = {
  video_id: "video7020",
  title: "a man is cooking pasta",
  collection: "msrvtt-1ka",
  rank: 1,
  score: 0.91,
  stage1_score: 0.34,
  rerank_score: 2.7,
  duration: 14.2,
  thumbnail_url: "/api/v1/videos/video7020/thumbnail?t=5.3",
  stream_url: "/api/v1/videos/video7020/stream",
  spans: [
    { start: 5.3, end: 11, score: 0.82 },
    { start: 12, end: 13.5, score: 0.4 },
  ],
  saliency: [0.1, 0.4, 0.9],
  saliency_fps: 1,
};

function withQuery(ui: React.ReactElement) {
  return <QueryClientProvider client={new QueryClient()}>{ui}</QueryClientProvider>;
}

describe("ResultCard", () => {
  it("shows rank, match, span and selection state", async () => {
    const onSelect = vi.fn();
    render(
      <ul>
        <ResultCard result={result} selected={false} collectionName="MSR-VTT 1k-A" onSelect={onSelect} />
      </ul>,
    );
    const button = screen.getByRole("button", { name: /a man is cooking pasta/ });
    expect(button).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByText("1. Similarity 0.91")).toBeInTheDocument();
    expect(screen.getByText("0:05 – 0:11")).toBeInTheDocument();
    expect(screen.getByText("MSR-VTT 1k-A · 0:14")).toBeInTheDocument();
    await userEvent.click(button);
    expect(onSelect).toHaveBeenCalled();
  });
});

describe("Controls", () => {
  it("submits the trimmed query on Enter", async () => {
    const onSubmit = vi.fn();
    render(<SearchBar onSubmit={onSubmit} />);
    await userEvent.type(screen.getByRole("searchbox"), "  dog park {enter}");
    expect(onSubmit).toHaveBeenCalledWith("dog park");
  });

  it("shows the selected model in a dropdown", async () => {
    const onChange = vi.fn();
    const models = [
      { id: "a", name: "Model A", description: "", embedding_dim: 512, supports_rerank: true, supports_localize: true, default: true, status: "ready" as const },
      { id: "b", name: "Model B", description: "", embedding_dim: 512, supports_rerank: false, supports_localize: true, default: false, status: "ready" as const },
    ];
    render(<ModelSwitch models={models} value="a" onChange={onChange} />);
    const dropdown = screen.getByRole("combobox", { name: "Model" });
    expect(dropdown).toHaveValue("a");
    await userEvent.selectOptions(dropdown, "b");
    expect(onChange).toHaveBeenCalledWith("b");
  });

  it("lists uploaded videos and makes unfinished videos unavailable", async () => {
    const onChange = vi.fn();
    const videos = [
      { id: "ready", title: "Tyre change", collection: "uploads", duration: 335, status: "ready", thumbnail_url: "", created_at: "2026-10-30T04:00:00" },
      { id: "working", title: "New clip", collection: "uploads", duration: 20, status: "processing", thumbnail_url: "", created_at: "2026-10-30T04:10:00" },
    ];
    render(<VideoSelect videos={videos} value="all" onChange={onChange} />);
    const dropdown = screen.getByRole("combobox", { name: "Search in" });
    expect(screen.getByRole("option", { name: /New clip.*Processing/ })).toBeDisabled();
    await userEvent.selectOptions(dropdown, "ready");
    expect(onChange).toHaveBeenCalledWith("ready");
  });

  it("re-rank is a real switch", async () => {
    const onChange = vi.fn();
    render(<RerankSwitch checked onChange={onChange} />);
    const sw = screen.getByRole("switch", { name: "Re-rank" });
    expect(sw).toHaveAttribute("aria-checked", "true");
    await userEvent.click(sw);
    expect(onChange).toHaveBeenCalledWith(false);
  });
});

describe("Player", () => {
  it("loops the selected span and moves between moments with arrow keys", () => {
    render(withQuery(<Player videoId="v" title="Clip" streamUrl="/s.mp4" duration={14.2} spans={result.spans} queryId="q_1" />));
    const video = screen.getByLabelText("Video: Clip") as HTMLVideoElement;
    expect(screen.getByText("Playing 0:05 – 0:11 · looping")).toBeInTheDocument();

    // Past the end of the span: the player jumps back to its start.
    Object.defineProperty(video, "currentTime", { configurable: true, writable: true, value: 11.5 });
    fireEvent.timeUpdate(video);
    expect(video.currentTime).toBe(5.3);

    const first = screen.getByRole("button", { name: "0:05 – 0:11 · Similarity 0.82" });
    first.focus();
    fireEvent.keyDown(first, { key: "ArrowRight" });
    expect(screen.getByRole("button", { name: "0:12 – 0:13 · Similarity 0.40" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText("Playing 0:12 – 0:13 · looping")).toBeInTheDocument();
  });

  it("stops looping once the user scrubs", () => {
    render(withQuery(<Player videoId="v" title="Clip" streamUrl="/s.mp4" duration={14.2} spans={result.spans} />));
    const video = screen.getByLabelText("Video: Clip");
    fireEvent.seeking(video); // not triggered by the player
    expect(screen.getByText("Playing full video")).toBeInTheDocument();
  });

  it("can replay a moment or play the video from the beginning", async () => {
    render(withQuery(<Player videoId="v" title="Clip" streamUrl="/s.mp4" duration={14.2} spans={result.spans} />));
    const video = screen.getByLabelText("Video: Clip") as HTMLVideoElement;
    await userEvent.click(screen.getByRole("button", { name: "Play full video" }));
    expect(video.currentTime).toBe(0);
    expect(screen.getByText("Playing full video")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Replay moment" }));
    expect(video.currentTime).toBe(5.3);
    expect(screen.getByText("Playing 0:05 – 0:11 · looping")).toBeInTheDocument();
  });

  it("asks for feedback and thanks the user", async () => {
    render(withQuery(<Player videoId="v" title="Clip" streamUrl="/s.mp4" duration={14.2} spans={result.spans} queryId="q_1" />));
    await userEvent.click(screen.getByRole("button", { name: "Yes" }));
    expect(screen.getByText("Thanks. Your answer helps us evaluate the model.")).toBeInTheDocument();
  });

  it("provides a downloadable clip link for the active moment", () => {
    render(withQuery(<Player videoId="vid1" title="Clip" streamUrl="/s.mp4" duration={14.2} spans={result.spans} />));
    const link = screen.getByRole("link", { name: "Download clip" });
    expect(link).toHaveAttribute("href", expect.stringContaining("/videos/vid1/clip?start=5.30&end=11.00"));
  });
});

describe("RankChange", () => {
  it("shows up, down, same and new", () => {
    render(
      <div>
        <RankChange change={2} />
        <RankChange change={-1} />
        <RankChange change={0} />
        <RankChange change="new" />
      </div>,
    );
    expect(screen.getByLabelText("Up 2")).toHaveTextContent("↑ 2");
    expect(screen.getByLabelText("Down 1")).toHaveTextContent("↓ 1");
    expect(screen.getByLabelText("Same rank")).toHaveTextContent("–");
    expect(screen.getByText("new")).toBeInTheDocument();
  });
});

describe("Generate tab and page", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("shows a Generate tab in the navigation bar", () => {
    vi.stubGlobal("localStorage", {
      getItem: () => null,
      setItem: () => undefined,
      removeItem: () => undefined,
    });
    render(
      <MemoryRouter>
        <NavBar />
      </MemoryRouter>,
    );
    const link = screen.getByRole("link", { name: "Generate" });
    expect(link).toHaveAttribute("href", "/generate");
  });

  it("renders Wan 2.1 standard quality UI and lists generated clips", async () => {
    const clip: GeneratedVideo = {
      id: "gen_abc123",
      job_id: "job_abc123",
      prompt: "A silver car driving through a green forest",
      negative_prompt: "blurry",
      seed: 42,
      model: "wan2.1-t2v-1.3b",
      model_label: "Wan 2.1 (T2V-1.3B)",
      quality: "standard",
      quality_label: "Standard (480p · 17 frames)",
      width: 832,
      height: 480,
      num_frames: 17,
      fps: 8,
      steps: 25,
      guidance_scale: 5.0,
      duration: 2.12,
      status: "ready",
      progress: 1,
      step_detail: "Video ready",
      video_url: "/api/v1/generate/gen_abc123/video",
      download_url: "/api/v1/generate/gen_abc123/video?download=true",
      thumbnail_url: "/api/v1/generate/gen_abc123/thumbnail",
      generation_time_sec: 235.4,
      created_at: "2026-12-03T12:00:00",
    };

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify([clip]), { status: 200, headers: { "Content-Type": "application/json" } }),
    );

    render(withQuery(<MemoryRouter><GeneratePage /></MemoryRouter>));
    expect(screen.getByRole("heading", { name: "Generate Video" })).toBeInTheDocument();
    expect(screen.getByText("Wan 2.1 (T2V-1.3B)")).toBeInTheDocument();
    expect(screen.getByText(/Standard quality/)).toBeInTheDocument();

    expect(await screen.findByLabelText("Generated video: A silver car driving through a green forest")).toBeInTheDocument();
    const dl = screen.getByRole("link", { name: "Download MP4" });
    expect(dl).toHaveAttribute("href", expect.stringContaining("/generate/gen_abc123/video?download=true"));

    await userEvent.click(screen.getByRole("button", { name: "Ocean waves rolling onto a quiet sandy beach at sunset" }));
    expect(screen.getByLabelText("Scene description")).toHaveValue(
      "Ocean waves rolling onto a quiet sandy beach at sunset",
    );
  });
});
