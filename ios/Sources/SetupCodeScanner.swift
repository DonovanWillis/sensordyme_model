import AVFoundation
import SwiftUI
import VisionKit

/// Scans the QR code on the SensorDyme's label (`SDSETUP:1:<device id>:<code>`,
/// docs/PAIRING_BACKEND_BINDING.md §6.3) so nobody has to type the setup code.
///
/// VisionKit's DataScannerViewController where the phone supports it, else an
/// AVFoundation metadata reader; typing or pasting stays on the setup screen
/// as the fallback. Only text that looks like a setup label is handed back
/// (`SetupCodeScan.accepts`), once. The code is never logged or written
/// anywhere: it goes straight to `SetupFlow.prove(entry:)`, which checks it
/// against the connected device.
struct SetupCodeScannerSheet: View {
    let onScan: (String) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var access = AVCaptureDevice.authorizationStatus(for: .video)

    var body: some View {
        NavigationStack {
            Group {
                switch access {
                case .authorized:
                    scanner
                case .notDetermined:
                    ProgressView()
                        .task {
                            _ = await AVCaptureDevice.requestAccess(for: .video)
                            access = AVCaptureDevice.authorizationStatus(for: .video)
                        }
                default:
                    unavailable("ORYN EDGE isn't allowed to use the camera. Allow it in Settings, or type the code from the label instead.")
                }
            }
            .navigationTitle("Scan the label")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                        .accessibilityIdentifier("setup.scan.cancel")
                }
            }
        }
    }

    @ViewBuilder private var scanner: some View {
        if DataScannerViewController.isSupported, DataScannerViewController.isAvailable {
            VisionCodeScanner(onScan: deliver)
                .ignoresSafeArea()
                .overlay { viewfinder }
                .accessibilityLabel("Camera viewfinder. Point it at the QR code on your SensorDyme's label.")
                .accessibilityIdentifier("setup.scan.viewfinder")
        } else if AVCaptureDevice.default(for: .video) != nil {
            MetadataCodeScanner(onScan: deliver)
                .ignoresSafeArea()
                .overlay { viewfinder }
                .accessibilityLabel("Camera viewfinder. Point it at the QR code on your SensorDyme's label.")
                .accessibilityIdentifier("setup.scan.viewfinder")
        } else {
            unavailable("This device has no camera that can scan. Type the code from the label instead.")
        }
    }

    /// Where to hold the label: a rounded frame in the middle of the picture
    /// and one line under it, on a plate so it reads over any background.
    private var viewfinder: some View {
        VStack(spacing: SD.Space.lg) {
            RoundedRectangle(cornerRadius: SD.Radius.xl, style: .continuous)
                .strokeBorder(SD.Colors.accent, lineWidth: 3)
                .frame(width: 240, height: 240)
            Text("Hold the QR code on the label inside the frame")
                .font(SD.Typography.callout.weight(.medium))
                .foregroundStyle(SD.Colors.textPrimary)
                .multilineTextAlignment(.center)
                .padding(.horizontal, SD.Space.md)
                .padding(.vertical, SD.Space.xs)
                .background(Capsule().fill(SD.Colors.surface))
        }
        .padding(SD.Space.lg)
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    private func unavailable(_ text: String) -> some View {
        VStack(spacing: SD.Space.md) {
            DSHero(symbol: "qrcode.viewfinder", tone: .warning, title: "Can't scan here", detail: text,
                   alignment: .center)
            if access == .denied || access == .restricted {
                Button {
                    DSSystemSettings.openAppSettings()
                } label: {
                    Label("Open Settings", systemImage: "gear")
                }
                .buttonStyle(SDButtonStyle(kind: .secondary, fullWidth: false))
            }
        }
        .padding(SD.Space.xl)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(SD.Colors.background.ignoresSafeArea())
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("setup.scan.unavailable")
    }

    private func deliver(_ text: String) {
        onScan(text)
    }
}

/// What the scanner accepts: a setup label, nothing else (a URL or any other
/// QR code in view is ignored rather than typed into the field).
enum SetupCodeScan {
    static func accepts(_ text: String) -> Bool {
        text.trimmingCharacters(in: .whitespacesAndNewlines).uppercased().hasPrefix("SDSETUP:")
    }
}

/// VisionKit's scanner, QR only, reporting the first setup label it sees.
private struct VisionCodeScanner: UIViewControllerRepresentable {
    let onScan: (String) -> Void

    func makeUIViewController(context: Context) -> DataScannerViewController {
        let controller = DataScannerViewController(recognizedDataTypes: [.barcode(symbologies: [.qr])],
                                                   qualityLevel: .balanced, isHighlightingEnabled: true)
        controller.delegate = context.coordinator
        try? controller.startScanning()
        return controller
    }

    func updateUIViewController(_ controller: DataScannerViewController, context: Context) {}

    static func dismantleUIViewController(_ controller: DataScannerViewController, coordinator: Coordinator) {
        controller.stopScanning()
    }

    func makeCoordinator() -> Coordinator { Coordinator(onScan: onScan) }

    final class Coordinator: NSObject, DataScannerViewControllerDelegate {
        let onScan: (String) -> Void
        private var delivered = false

        init(onScan: @escaping (String) -> Void) { self.onScan = onScan }

        func dataScanner(_ dataScanner: DataScannerViewController, didAdd addedItems: [RecognizedItem],
                         allItems: [RecognizedItem]) {
            for item in addedItems {
                guard !delivered, case .barcode(let code) = item, let text = code.payloadStringValue,
                      SetupCodeScan.accepts(text) else { continue }
                delivered = true
                dataScanner.stopScanning()
                onScan(text)
                return
            }
        }
    }
}

/// The AVFoundation fallback for phones without DataScanner support.
private struct MetadataCodeScanner: UIViewControllerRepresentable {
    let onScan: (String) -> Void

    func makeUIViewController(context: Context) -> ScannerController {
        ScannerController(onScan: onScan)
    }

    func updateUIViewController(_ controller: ScannerController, context: Context) {}

    final class ScannerController: UIViewController, AVCaptureMetadataOutputObjectsDelegate {
        private let onScan: (String) -> Void
        private let session = AVCaptureSession()
        private var preview: AVCaptureVideoPreviewLayer?
        private var delivered = false

        init(onScan: @escaping (String) -> Void) {
            self.onScan = onScan
            super.init(nibName: nil, bundle: nil)
        }

        required init?(coder: NSCoder) { nil }

        override func viewDidLoad() {
            super.viewDidLoad()
            view.backgroundColor = .black
            guard let camera = AVCaptureDevice.default(for: .video),
                  let input = try? AVCaptureDeviceInput(device: camera), session.canAddInput(input) else { return }
            session.addInput(input)
            let output = AVCaptureMetadataOutput()
            guard session.canAddOutput(output) else { return }
            session.addOutput(output)
            output.setMetadataObjectsDelegate(self, queue: .main)
            output.metadataObjectTypes = [.qr]
            let layer = AVCaptureVideoPreviewLayer(session: session)
            layer.videoGravity = .resizeAspectFill
            view.layer.addSublayer(layer)
            preview = layer
        }

        override func viewDidLayoutSubviews() {
            super.viewDidLayoutSubviews()
            preview?.frame = view.bounds
        }

        override func viewWillAppear(_ animated: Bool) {
            super.viewWillAppear(animated)
            let session = session
            DispatchQueue.global(qos: .userInitiated).async { session.startRunning() }
        }

        override func viewWillDisappear(_ animated: Bool) {
            super.viewWillDisappear(animated)
            let session = session
            DispatchQueue.global(qos: .userInitiated).async { session.stopRunning() }
        }

        func metadataOutput(_ output: AVCaptureMetadataOutput, didOutput metadataObjects: [AVMetadataObject],
                            from connection: AVCaptureConnection) {
            guard !delivered else { return }
            for object in metadataObjects {
                guard let code = object as? AVMetadataMachineReadableCodeObject, let text = code.stringValue,
                      SetupCodeScan.accepts(text) else { continue }
                delivered = true
                onScan(text)
                return
            }
        }
    }
}
