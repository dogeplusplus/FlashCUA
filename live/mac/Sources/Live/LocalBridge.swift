import AppKit
import Foundation

/// Manages an embedded local_server.py process and a macOS menu bar item so
/// Live.app can be launched directly (like oMLX.app) with no shell script or terminal.
@MainActor final class LocalBridge: NSObject, NSMenuDelegate {
    static let shared = LocalBridge()

    struct Config: Decodable {
        let repo: String
        let python: String
        let livenet: String
        let base_url: String
        let default_model: String?
        let default_asr: String?
    }

    private var config: Config?
    private var proc: Process?
    private var logHandle: FileHandle?
    private var statusItem: NSStatusItem?
    private var availableModels: [String] = []
    private weak var appModel: Model?

    private let logURL: URL = FileManager.default.homeDirectoryForCurrentUser
        .appending(path: "Library/Logs/FlashCUA-local.log")

    var baseURL: String {
        get { UserDefaults.standard.string(forKey: "local_base_url") ?? config?.base_url ?? "http://127.0.0.1:8000/v1" }
        set { UserDefaults.standard.set(newValue, forKey: "local_base_url") }
    }

    var apiKey: String {
        get { UserDefaults.standard.string(forKey: "local_api_key") ?? "" }
        set { UserDefaults.standard.set(newValue, forKey: "local_api_key") }
    }

    var selectedModel: String {
        get { UserDefaults.standard.string(forKey: "local_model") ?? config?.default_model ?? "" }
        set { UserDefaults.standard.set(newValue, forKey: "local_model") }
    }

    var selectedASR: String {
        get { UserDefaults.standard.string(forKey: "local_asr") ?? config?.default_asr ?? "parakeet" }
        set { UserDefaults.standard.set(newValue, forKey: "local_asr") }
    }

    var selectedThinking: String {
        get { UserDefaults.standard.string(forKey: "local_thinking") ?? "auto" }
        set { UserDefaults.standard.set(newValue, forKey: "local_thinking") }
    }

    var batchActions: Bool {
        get { UserDefaults.standard.bool(forKey: "local_batch") }
        set { UserDefaults.standard.set(newValue, forKey: "local_batch") }
    }

    var creativeMode: Bool {
        get { UserDefaults.standard.bool(forKey: "local_creative") }
        set { UserDefaults.standard.set(newValue, forKey: "local_creative") }
    }

    var controlMode: String {
        get { UserDefaults.standard.string(forKey: "local_control_mode") ?? "background" }
        set { UserDefaults.standard.set(newValue, forKey: "local_control_mode") }
    }

    func bootstrap(model: Model) {
        self.appModel = model
        loadConfig()
        setupStatusBar()
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(handleTerminate),
            name: NSApplication.willTerminateNotification,
            object: nil
        )
        refreshModels()
        // Auto-clean any orphaned local_server.py from a previous crash/kill before starting fresh.
        if opt("relay") == nil, config != nil {
            cleanupOrphanServer()
            if !isPortOpen(port: 9000) {
                syncVoiceDefault()
                startServer()
            }
        }
    }

    /// Terminates any orphaned local_server.py recorded in ~/live/local_server.pid so
    /// launching FlashCUA.app never silently reconnects to a stale background server.
    private func cleanupOrphanServer() {
        let pidURL = FileManager.default.homeDirectoryForCurrentUser.appending(path: "live/local_server.pid")
        guard let raw = try? String(contentsOf: pidURL, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
              let pid = pid_t(raw), pid > 1, pid != ProcessInfo.processInfo.processIdentifier else { return }
        if kill(pid, 0) == 0 {
            kill(pid, SIGTERM)
            let deadline = Date().addingTimeInterval(1.0)
            while kill(pid, 0) == 0 && Date() < deadline { usleep(40_000) }
            if kill(pid, 0) == 0 { kill(pid, SIGKILL) }
        }
        try? FileManager.default.removeItem(at: pidURL)
    }

    func applyProviderSettings(baseURL newURL: String, apiKey newKey: String, model newModel: String) {
        if !newURL.isEmpty { baseURL = newURL }
        apiKey = newKey
        selectedModel = newModel
        refreshModels()
        startServer()
    }

    private func loadConfig() {
        let fm = FileManager.default
        if let url = Bundle.main.url(forResource: "local_config", withExtension: "json"),
           let data = try? Data(contentsOf: url),
           let cfg = try? JSONDecoder().decode(Config.self, from: data),
           fm.isExecutableFile(atPath: cfg.python) {
            config = cfg
            return
        }
        // Fallback: if Live.app is sitting inside <repo>/live/mac/Live.app
        let bundleDir = Bundle.main.bundleURL.deletingLastPathComponent()
        let repo = bundleDir.deletingLastPathComponent().deletingLastPathComponent()
        let py = repo.appending(path: ".venv-local/bin/python").path
        let livenet = repo.appending(path: "live/net/target/release/liblivenet.dylib").path
        if fm.isExecutableFile(atPath: py), fm.fileExists(atPath: livenet) {
            config = Config(
                repo: repo.path,
                python: py,
                livenet: livenet,
                base_url: "http://127.0.0.1:8000/v1",
                default_model: nil,
                default_asr: "parakeet"
            )
        }
    }

    private func syncVoiceDefault() {
        if selectedASR == "mac" {
            UserDefaults.standard.set("mac", forKey: "voice")
        } else {
            UserDefaults.standard.removeObject(forKey: "voice")
        }
    }

    private func isPortOpen(port: UInt16) -> Bool {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr)
        let res = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        return res == 0
    }

    func startServer() {
        guard let cfg = config else { return }
        stopServer()

        let script = URL(fileURLWithPath: cfg.repo).appending(path: "live/local_server.py").path
        guard FileManager.default.fileExists(atPath: script) else { return }

        var args = [script, "--base-url", baseURL, "--thinking", selectedThinking]
        if !selectedModel.isEmpty {
            args += ["--model", selectedModel]
        }
        if batchActions {
            args.append("--batch")
        }
        if creativeMode {
            args.append("--creative")
        }
        let asrArg = (selectedASR == "parakeet" || selectedASR == "openai") ? selectedASR : "none"
        args += ["--asr", asrArg]

        let p = Process()
        p.executableURL = URL(fileURLWithPath: cfg.python)
        p.arguments = args
        var env = ProcessInfo.processInfo.environment
        env["LIVENET"] = cfg.livenet
        env["PYTHONUNBUFFERED"] = "1"
        if !apiKey.isEmpty {
            env["FLASHCUA_API_KEY"] = apiKey
        }
        p.environment = env

        try? FileManager.default.createDirectory(at: logURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        if let fh = try? FileHandle(forWritingTo: logURL) {
            fh.truncateFile(atOffset: 0)
            p.standardOutput = fh
            p.standardError = fh
            logHandle = fh
        }

        do {
            try p.run()
            proc = p
        } catch {
            NSLog("FlashCUA LocalBridge failed to start server: \(error)")
        }
    }

    func stopServer() {
        guard let p = proc else { return }
        if p.isRunning {
            p.terminate()
            let deadline = Date().addingTimeInterval(1.5)
            while p.isRunning && Date() < deadline {
                usleep(50_000)
            }
            if p.isRunning {
                kill(p.processIdentifier, SIGKILL)
            }
        }
        proc = nil
        try? logHandle?.close()
        logHandle = nil
    }

    @objc private func handleTerminate() {
        stopServer()
    }

    // ---- Menu bar UI ----
    private func setupStatusBar() {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        if let btn = item.button {
            btn.image = Self.makeMenuBarIcon()
            btn.toolTip = "FlashCUA Local"
        }
        let menu = NSMenu()
        menu.delegate = self
        item.menu = menu
        statusItem = item
    }

    /// Official FlashCUA two-circle mark (coral #ff5a36 + dark #141418) for the menu bar.
    private static func makeMenuBarIcon() -> NSImage {
        let size = NSSize(width: 18, height: 18)
        let img = NSImage(size: size, flipped: false) { _ in
            NSColor(red: 1.0, green: 0.353, blue: 0.212, alpha: 1.0).setFill()
            NSBezierPath(ovalIn: NSRect(x: 2.0, y: 5.0, width: 8.0, height: 8.0)).fill()
            NSColor.labelColor.setFill()
            NSBezierPath(ovalIn: NSRect(x: 10.5, y: 6.0, width: 6.0, height: 6.0)).fill()
            return true
        }
        img.isTemplate = false
        return img
    }

    func menuWillOpen(_ menu: NSMenu) {
        refreshModels()
        rebuildMenu(menu)
    }

    /// Pops up the full FlashCUA settings menu directly from the floating pill
    /// (works even when macOS's menu bar is hidden in fullscreen apps or crowded by Screen Sharing).
    func popUpMenuFromPanel() {
        let menu = NSMenu()
        refreshModels()
        rebuildMenu(menu)
        if let p = LiveApp.panel, let view = p.contentView {
            menu.popUp(positioning: nil, at: NSPoint(x: view.bounds.maxX - 36, y: 8), in: view)
        } else {
            menu.popUp(positioning: nil, at: NSEvent.mouseLocation, in: nil)
        }
    }

    private func rebuildMenu(_ menu: NSMenu) {
        menu.removeAllItems()

        let title = NSMenuItem(title: "FlashCUA Local", action: nil, keyEquivalent: "")
        title.isEnabled = false
        menu.addItem(title)

        let statusText = proc?.isRunning == true
            ? "Server: running (127.0.0.1:9000)"
            : (isPortOpen(port: 9000) ? "Server: external (127.0.0.1:9000)" : "Server: stopped")
        let st = NSMenuItem(title: statusText, action: nil, keyEquivalent: "")
        st.isEnabled = false
        menu.addItem(st)

        menu.addItem(.separator())

        let togglePill = NSMenuItem(
            title: (LiveApp.panel?.isVisible == true) ? "Hide Floating Pill" : "Show Floating Pill",
            action: #selector(togglePanelVisibility),
            keyEquivalent: ""
        )
        togglePill.target = self
        menu.addItem(togglePill)

        let toggleMic = NSMenuItem(
            title: (appModel?.listening == true) ? "Pause Voice Listening (⌥Space)" : "Resume Voice Listening (⌥Space)",
            action: #selector(toggleVoiceListening),
            keyEquivalent: ""
        )
        toggleMic.target = self
        menu.addItem(toggleMic)

        let toggleDebug = NSMenuItem(
            title: DebugDrawer.shared.isVisible ? "Hide Thinking Drawer" : "Show Thinking Drawer",
            action: #selector(toggleDebugDrawer),
            keyEquivalent: "d"
        )
        toggleDebug.target = self
        menu.addItem(toggleDebug)

        // Model submenu
        let modelMenu = NSMenu()
        let autoItem = NSMenuItem(title: "Auto-detect VLM", action: #selector(pickModel(_:)), keyEquivalent: "")
        autoItem.target = self
        autoItem.representedObject = ""
        autoItem.state = selectedModel.isEmpty ? .on : .off
        modelMenu.addItem(autoItem)
        if !availableModels.isEmpty {
            modelMenu.addItem(.separator())
            for mid in availableModels {
                let mi = NSMenuItem(title: mid, action: #selector(pickModel(_:)), keyEquivalent: "")
                mi.target = self
                mi.representedObject = mid
                mi.state = (selectedModel == mid) ? .on : .off
                modelMenu.addItem(mi)
            }
        }
        let modelRoot = NSMenuItem(title: "Model: \(selectedModel.isEmpty ? "Auto" : selectedModel)", action: nil, keyEquivalent: "")
        modelRoot.submenu = modelMenu
        menu.addItem(modelRoot)

        // Voice ASR submenu
        let asrMenu = NSMenu()
        for (id, label) in [("parakeet", "Parakeet MLX (Local, Fast)"), ("mac", "macOS Built-in Speech"), ("none", "Off (Text Only)")] {
            let ai = NSMenuItem(title: label, action: #selector(pickASR(_:)), keyEquivalent: "")
            ai.target = self
            ai.representedObject = id
            ai.state = (selectedASR == id) ? .on : .off
            asrMenu.addItem(ai)
        }
        let asrRoot = NSMenuItem(title: "Voice: \(selectedASR)", action: nil, keyEquivalent: "")
        asrRoot.submenu = asrMenu
        menu.addItem(asrRoot)

        // Thinking submenu
        let thinkMenu = NSMenu()
        for (id, label) in [("auto", "Auto (Low for Qwen4/Glimmer)"), ("off", "Off (Fastest)"), ("low", "Low"), ("medium", "Medium (Complex Tasks)")] {
            let ti = NSMenuItem(title: label, action: #selector(pickThinking(_:)), keyEquivalent: "")
            ti.target = self
            ti.representedObject = id
            ti.state = (selectedThinking == id) ? .on : .off
            thinkMenu.addItem(ti)
        }
        let thinkRoot = NSMenuItem(title: "Thinking: \(selectedThinking)", action: nil, keyEquivalent: "")
        thinkRoot.submenu = thinkMenu
        menu.addItem(thinkRoot)

        let batchItem = NSMenuItem(title: "Batch Chained Actions (»)", action: #selector(toggleBatch), keyEquivalent: "")
        batchItem.target = self
        batchItem.state = (batchActions || creativeMode) ? .on : .off
        menu.addItem(batchItem)

        let creativeItem = NSMenuItem(title: "Creative / Spatial Mode (Drawing)", action: #selector(toggleCreative), keyEquivalent: "")
        creativeItem.target = self
        creativeItem.state = creativeMode ? .on : .off
        menu.addItem(creativeItem)

        // Control Mode submenu (Background AXPress + snap-back vs Drive hardware cursor)
        let ctrlMenu = NSMenu()
        for (id, label) in [
            ("background", "Background (AXPress + Cursor Snap-Back)"),
            ("drive", "Drive (Hardware Cursor — Games & Drawing)")
        ] {
            let ci = NSMenuItem(title: label, action: #selector(pickControlMode(_:)), keyEquivalent: "")
            ci.target = self
            ci.representedObject = id
            ci.state = (controlMode == id) ? .on : .off
            ctrlMenu.addItem(ci)
        }
        let ctrlRoot = NSMenuItem(title: "Control: \(controlMode == "drive" ? "Drive" : "Background")", action: nil, keyEquivalent: "")
        ctrlRoot.submenu = ctrlMenu
        menu.addItem(ctrlRoot)

        menu.addItem(.separator())

        let settingsItem = NSMenuItem(title: "Provider & Settings…", action: #selector(openSettingsWindow), keyEquivalent: ",")
        settingsItem.target = self
        menu.addItem(settingsItem)

        let restartItem = NSMenuItem(title: "Restart Local Server", action: #selector(restartAction), keyEquivalent: "r")
        restartItem.target = self
        menu.addItem(restartItem)

        let logItem = NSMenuItem(title: "Open Server Log", action: #selector(openLog), keyEquivalent: "")
        logItem.target = self
        menu.addItem(logItem)

        menu.addItem(.separator())

        let quitItem = NSMenuItem(title: "Quit FlashCUA", action: #selector(quitApp), keyEquivalent: "q")
        quitItem.target = self
        menu.addItem(quitItem)
    }

    private func refreshModels() {
        guard let url = URL(string: "\(baseURL.trimmingCharacters(in: CharacterSet(charactersIn: "/")))/models") else { return }
        var req = URLRequest(url: url, timeoutInterval: 4)
        if !apiKey.isEmpty {
            req.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        Task.detached {
            guard let (data, _) = try? await URLSession.shared.data(for: req),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let list = obj["data"] as? [[String: Any]] else { return }
            let skip = ["assistant", "dflash", "draft", "embed", "rerank", "markitdown", "whisper"]
            let vlms = list.compactMap { m -> String? in
                guard let id = m["id"] as? String else { return nil }
                if let t = m["model_type"] as? String { return t == "vlm" ? id : nil }
                return skip.contains(where: { id.lowercased().contains($0) }) ? nil : id
            }
            await MainActor.run {
                self.availableModels = vlms
            }
        }
    }

    @objc private func togglePanelVisibility() {
        guard let p = LiveApp.panel else { return }
        if p.isVisible { p.orderOut(nil) } else { p.orderFrontRegardless() }
    }

    @objc private func toggleVoiceListening() {
        appModel?.micButton()
    }

    @objc private func toggleDebugDrawer() {
        DebugDrawer.shared.toggle()
    }

    @objc private func pickModel(_ sender: NSMenuItem) {
        selectedModel = (sender.representedObject as? String) ?? ""
        startServer()
    }

    @objc private func pickASR(_ sender: NSMenuItem) {
        selectedASR = (sender.representedObject as? String) ?? "parakeet"
        syncVoiceDefault()
        startServer()
    }

    @objc private func pickThinking(_ sender: NSMenuItem) {
        selectedThinking = (sender.representedObject as? String) ?? "auto"
        startServer()
    }

    @objc private func toggleBatch() {
        batchActions.toggle()
        startServer()
    }

    @objc private func toggleCreative() {
        creativeMode.toggle()
        startServer()
    }

    @objc private func pickControlMode(_ sender: NSMenuItem) {
        let modeStr = (sender.representedObject as? String) ?? "background"
        controlMode = modeStr
        appModel?.setControlMode(Hands.ControlMode(rawValue: modeStr) ?? .background)
    }

    @objc private func openSettingsWindow() {
        SettingsWindow.shared.show()
    }

    @objc private func restartAction() {
        startServer()
    }

    @objc private func openLog() {
        NSWorkspace.shared.open(logURL)
    }

    @objc private func quitApp() {
        stopServer()
        NSApp.terminate(nil)
    }
}
