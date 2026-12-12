import SwiftUI

/// A device's event history — what used to be the "Recent activity" card on the
/// device screen, given its own page so the device screen can stay about the
/// camera and what it is watching for.
///
/// Same data, same endpoint (`GET /v1/devices/{id}/events`), same detail sheet
/// (EventDetailView, with "why did this alert fire"). Nothing about how events
/// are produced, stored or notified changed; only where the list lives.
struct EventHistoryView: View {
    @EnvironmentObject private var state: AppState
    let device: Device
    /// Whatever the device screen already had, so this opens populated rather
    /// than blank while its own fetch is in flight.
    let initialEvents: [EventItem]

    @State private var events: [EventItem] = []
    @State private var hasLoaded = false
    @State private var errorMessage: String?
    @State private var selectedEvent: EventItem?
    @State private var filter: Filter = .all
    @State private var reloadGuard = LatestRequestGuard()
    @State private var localNotes: [String: String] = [:]

    /// All and Alerts, then a filter per kind of event: People, Falls and
    /// Motion always, and any other kind the loaded history holds (Driving,
    /// Baby, Device, Other), from each event's own type.
    enum Filter: Hashable, Identifiable {
        case all, alerts
        case kind(EventCategory)

        var id: String {
            switch self {
            case .all: "all"
            case .alerts: "alerts"
            case .kind(let category): category.rawValue
            }
        }

        var title: String {
            switch self {
            case .all: "All"
            case .alerts: "Alerts"
            case .kind(let category): category.title
            }
        }

        var symbol: String? {
            switch self {
            case .all: nil
            case .alerts: "bell.fill"
            case .kind(let category): category.symbol
            }
        }

        func includes(_ event: EventItem) -> Bool {
            switch self {
            case .all: true
            // "Alerts" uses the same test the device screen and the notification
            // layer use, so the three can never disagree about what counted.
            case .alerts: event.isCritical || event.isConfigured
            case .kind(let category): EventCategory(type: event.type) == category
            }
        }
    }

    private var filters: [Filter] {
        let present = Set(events.map { EventCategory(type: $0.type) })
        let kinds = EventCategory.allCases.filter { EventCategory.core.contains($0) || present.contains($0) }
        return [.all, .alerts] + kinds.map { .kind($0) }
    }

    private var visible: [EventItem] { events.filter(filter.includes) }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: SD.Space.md) {
                if let errorMessage {
                    ConnectionBanner(message: errorMessage) { await reload() }
                }

                // The shape of today: when things happened and how much they
                // mattered. A tap on an hour opens its newest event.
                if !events.isEmpty {
                    EventTimeline(events: events) { selectedEvent = $0 }
                }

                filterBar

                list
            }
            .padding(.horizontal, SD.Space.md)
            .padding(.top, SD.Space.xs)
            .padding(.bottom, SD.Space.xl)
            .sdAnimation(SD.Motion.standard, value: filter)
        }
        .orynScreen()
        .navigationTitle("Event history")
        .navigationBarTitleDisplayMode(.inline)
        .sheet(item: $selectedEvent) { event in
            EventDetailView(device: device, event: event, allEvents: events)
        }
        .refreshable { await reload() }
        .task {
            if events.isEmpty { events = EventFeed.ordered(initialEvents) }
            await reload()
        }
    }

    /// One row of chips, scrolling sideways to the screen's edges.
    private var filterBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: SD.Space.xs) {
                ForEach(filters) { option in
                    SDFilterChip(title: option.title, symbol: option.symbol,
                                 count: option == .all ? nil : events.filter(option.includes).count,
                                 selected: filter == option) {
                        filter = option
                    }
                    .accessibilityIdentifier("history.filter.\(option.id)")
                }
            }
            .padding(.horizontal, SD.Space.md)
        }
        .padding(.horizontal, -SD.Space.md)
    }

    @ViewBuilder private var list: some View {
        if visible.isEmpty {
            if !hasLoaded && events.isEmpty {
                SDLoadingState(message: "Loading events…")
            } else {
                SDEmptyState(
                    icon: emptyIcon,
                    title: emptyTitle,
                    message: events.isEmpty || filter == .all
                        ? "Events appear here as soon as \(device.name) sees something worth telling you about."
                        : "Nothing of this kind in the loaded history. Choose All to see everything."
                )
                .background(RoundedRectangle(cornerRadius: SD.Radius.lg, style: .continuous).fill(SD.Colors.surface))
            }
        } else {
            // A chronological flow grouped by day; a row opens the event and
            // "why this happened".
            ActivityTimeline(events: visible, notes: localNotes) { selectedEvent = $0 }
        }
    }

    private var emptyIcon: String {
        switch filter {
        case .all: "clock"
        case .alerts: "bell.slash"
        case .kind(let category): category.symbol
        }
    }

    private var emptyTitle: String {
        switch filter {
        case .all: "Nothing to report"
        case .alerts: "No alerts"
        case .kind(let category): category.emptyTitle
        }
    }

    private func reload() async {
        let token = reloadGuard.begin()
        do {
            let fetched = try await state.backend.events(deviceID: device.id, limit: 200)
            guard reloadGuard.isLatest(token) else { return }
            // Merged, not replaced (M8.3): one copy per event, a newer alert
            // report kept over a stale one, ordered by when it happened.
            events = EventFeed.merge(events, fetched)
            errorMessage = nil
        } catch let error as APIError where error.isAuthFailure {
            guard reloadGuard.isLatest(token) else { return }
            state.expireSession(error.message)
        } catch {
            guard reloadGuard.isLatest(token) else { return }
            errorMessage = error.localizedDescription
        }
        await mergeLocal(token)
        if reloadGuard.isLatest(token) { hasLoaded = true }
    }

    /// M12 (C4): the camera's own history when it answers this iPhone on this
    /// network, one row per event_key with the account's. Rows the account
    /// doesn't have yet say so ("Not yet backed up", "On this camera only").
    private func mergeLocal(_ token: Int) async {
        guard !state.isDemo, let hardwareID = device.hardwareId,
              LocalAccessCenter.shared.device(hardwareID)?.enrolment == .active,
              let page = try? await LocalAccessCenter.shared.events(hardwareID, limit: 200),
              reloadGuard.isLatest(token) else { return }
        let merged = LocalHistory.merge(account: events.filter { $0.eventID != nil }, local: page.events,
                                        fetchedAt: Date())
        events = merged.events
        localNotes = merged.notes
    }
}
