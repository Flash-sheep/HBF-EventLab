#include "hbf_eventlab/runtime/simulation_session.hpp"
#include <algorithm>

namespace hbf_eventlab {
void SimulationSession::initialize_read_only_range(GlobalByteAddress address, std::uint64_t bytes,
                                                  std::uint64_t content) {
    outside_execution();
    healthy();
    const auto& values = config_.values();
    const auto& g = config_.description().geometry();
    const auto group = checked_mul(checked_mul(g.block_group_dlus(), dlu_bytes), g.host_channels);
    const auto page_group = checked_mul(dlu_bytes, g.host_channels);
    if (started_ || input_closed_ || !host_.activity().drained() || values.address.interleave_bytes != host_unit_bytes ||
        address.value < values.address.global_base.value ||
        (address.value - values.address.global_base.value) % group || !bytes || bytes % page_group)
        throw std::invalid_argument("Initial HBF data requires an idle session and block-aligned 64B striped coverage");
    interleaver_.map(GlobalByteAddress{checked_add(address.value, bytes - 1)});
    const auto lane_count = g.lanes();
    for (std::uint64_t offset = 0; offset < bytes; offset += group) {
        const auto dlus = std::min(group, bytes - offset) / page_group;
        for (std::uint64_t lane = 0; lane < std::min(lane_count, dlus); ++lane) {
            const auto pages = static_cast<PageId>(1 + (dlus - 1 - lane) / lane_count);
            for (ChannelId channel = 0; channel < g.host_channels; ++channel) {
                const auto first = GlobalByteAddress{address.value + offset + lane * page_group + channel * host_unit_bytes};
                const auto physical = device_.capacity_.inspect(interleaver_.map(first));
                device_.media_.initialize_block(physical, pages, first, lane_count * page_group,
                                                host_unit_bytes * g.host_channels, content);
            }
        }
    }
}
void SimulationSession::complete_idle_read_pages(const std::vector<IdleReadPage>& pages,
                                                const std::vector<IdleCacheAction>& actions) {
    outside_execution();
    healthy();
    if (next_event_time() || !host_.activity().drained() || !device_.activity().drained())
        throw std::logic_error("batch cache update requires an idle session");
    device_.complete_idle_read_pages(pages, actions);
}
namespace {
struct FlagScope {
    bool& flag;
    explicit FlagScope(bool& value):flag(value) { flag=true; }
    ~FlagScope() { flag=false; }
};
}
void SimulationSession::adopt_read_return_tails(const std::vector<IdleReadPage>& pages,
        const std::vector<IdleCacheAction>& actions, const std::vector<ReadReturnTail>& tails,
        const std::vector<std::pair<Tick,std::function<void()>>>& completions) {
    outside_execution();healthy();
    if(input_closed_ || !accepts_at_floor() || next_event_time() ||
       !host_.activity().drained() || !device_.activity().drained() ||
       device_.configuration().ucie_scheduler!="fifo")
        throw std::logic_error("read return handoff requires an open idle FIFO tick");
    const auto& config=device_.configuration();
    const auto propagation=config.ucie.overhead.response_fixed_latency.value;
    const auto serialization=config.ucie.serialization(config.ucie.overhead.response_control_bytes
                                                        + host_unit_bytes).value;
    std::size_t count=0;
    std::set<ChannelId> channels;
    std::set<Tick> delivery_times;
    const auto egress_limit=std::min(config.buffers.egress.entries,config.buffers.egress.payload_bytes/host_unit_bytes);
    for(const auto& tail:tails) {
        const auto queued=tail.future_admissions.size();
        if(tail.channel>=device_.description().geometry().host_channels || !channels.insert(tail.channel).second ||
           tail.deliveries.size()>device_.description().configuration().mocs_selected ||
           queued>tail.deliveries.size() || tail.deliveries.size()-queued>egress_limit ||
           (queued && (tail.deliveries.size()-queued!=egress_limit ||
            !std::equal(tail.future_admissions.begin(),tail.future_admissions.end(),tail.deliveries.begin()))))
            throw std::invalid_argument("invalid imported FIFO occupancy");
        for(const auto& [at,address]:tail.cache_releases)
            if(address.channel!=tail.channel ||
               !std::binary_search(tail.future_admissions.begin(),tail.future_admissions.end(),at))
                throw std::invalid_argument("invalid imported cache release");
        std::optional<Tick> prior;
        for(const auto due:tail.deliveries) {
            if(due<now() || due.value<propagation ||
               (prior && (due.value<prior->value || due.value-prior->value!=serialization)))
                throw std::invalid_argument("invalid imported FIFO delivery time");
            prior=due;
            delivery_times.insert(due);
        }
        count+=tail.deliveries.size();
    }
    const auto capacity=input_capacity();
    if(!count || (capacity.limit && count>capacity.limit-capacity.resident) ||
       std::any_of(completions.begin(),completions.end(),[&](const auto& entry) {
           return !entry.second || !delivery_times.count(entry.first);
       })) throw std::invalid_argument("invalid imported read completion or Host capacity");
    device_.complete_idle_read_pages(pages,actions);
    host_.reserve_read_returns(count);
    for(const auto& tail:tails) device_.reserve_read_return_tail(tail,[this]{host_.release_read_return();});
    for(const auto& [at,callback]:completions) {
        events_.schedule_at(at,EventPhase::Completion,[this,callback] {
            // Device deliveries at this tick first enqueue Host release in Arrival.
            events_.schedule_at(events_.now(),EventPhase::Arrival,[this,callback] {
                FlagScope feedback(in_feedback_);callback();
            });
        });
    }
}
SimulationSession::SimulationSession(ResolvedSimulationConfiguration config,IStatisticsSink* sink,RuntimeProfile* profile)
    :config_(std::move(config)),device_(config_.description(),config_.values().execution,events_),
     interleaver_(config_.values().address.global_base,config_.description().geometry().host_channels,
                  config_.description().geometry().channel_bytes(),config_.values().address.interleave_bytes),
     host_(device_,events_,interleaver_,config_.values().host),limits_(config_.values().run) {
    events_.set_limits(limits_.events);
    device_.set_program_outcome(make_program_outcome(config_.values().faults));
    if(sink) { device_.set_statistics_sink(*sink);host_.set_statistics_sink(*sink); }
    if(profile) {host_.set_runtime_profile(*profile);device_.set_runtime_profile(*profile);}
}
void SimulationSession::outside_execution() const {
    if(running_)throw std::logic_error("session operation is external-only and not reentrant");
}
void SimulationSession::set_program_outcome(std::function<ProgramOutcome(const ProgramOperation&)> outcome) {
    outside_execution();healthy();
    if(started_ || input_closed_ || !outcome)
        throw std::logic_error("install nonempty fault model before session input/advance/close");
    device_.set_program_outcome(std::move(outcome));
}
void SimulationSession::healthy() const {
    if(failure_)throw std::logic_error("session has a terminal model/implementation error");
}
void SimulationSession::start() {
    if(!started_) { host_.start_incremental();started_=true; }
}
void SimulationSession::set_completion_handler(std::function<void(const GlobalCompletion&)> handler) {
    outside_execution();healthy();
    if(started_ || input_closed_ || !handler)throw std::logic_error("attach a nonempty completion handler before session input/advance/close");
    host_.set_completion_handler([this,handler=std::move(handler)](const GlobalCompletion& result) {
        FlagScope feedback(in_feedback_);
        handler(result);
    });
}
void SimulationSession::submit(const std::vector<GlobalRequest>& input) {
    const auto r=try_submit(input);
    if(r.disposition!=InputDisposition::Registered)
        throw std::invalid_argument(r.disposition==InputDisposition::TooLarge?"input batch exceeds resident budget":"input backpressured; use try_submit");
}
void SimulationSession::set_device_trace(std::function<void(const DeviceTrace&)> trace) {
    outside_execution();
    healthy();
    if (started_ || input_closed_) throw std::logic_error("attach device trace before starting Session");
    device_.set_trace(std::move(trace));
}
void SimulationSession::enable_fifo_response_batching() {
    outside_execution();
    healthy();
    if (started_ || input_closed_) throw std::logic_error("configure batching before starting Session");
    device_.enable_fifo_response_batching();
}
void SimulationSession::enable_striped_writes() {
    outside_execution();
    healthy();
    if (started_ || input_closed_) throw std::logic_error("configure write batching before starting Session");
    const auto& values = config_.values();
    if (values.address.interleave_bytes == host_unit_bytes && values.host.writes == WriteCommandMode::Burst4096)
        host_.striped_writes_ = true;
}
void SimulationSession::set_input_capacity_handler(std::function<void(InputCapacity)> handler) {
    outside_execution();healthy();
    if(started_||input_closed_||!handler)throw std::logic_error("attach capacity handler before session input/advance/close");
    host_.set_input_capacity_handler([this,handler=std::move(handler)](InputCapacity c) {
        FlagScope feedback(in_feedback_);handler(c);
    });
}
InputAdmission SimulationSession::try_submit(const std::vector<GlobalRequest>& input) {
    outside_execution();healthy();
    if(input_closed_)throw std::logic_error("external input is closed");
    for(const auto& r:input)
        if(r.not_before<input_floor() || (!accepts_at_floor() && r.not_before==input_floor()))
            throw std::invalid_argument("external request is before the open input boundary or in an already entered tick");
    if(!started_) {
        auto result=host_.try_start_incremental(input);
        started_=result.disposition==InputDisposition::Registered;return result;
    }
    return host_.try_submit(input);
}
void SimulationSession::submit_feedback(const std::vector<GlobalRequest>& input) {
    const auto r=try_submit_feedback(input);
    if(r.disposition!=InputDisposition::Registered)
        throw std::invalid_argument(r.disposition==InputDisposition::TooLarge?"feedback batch exceeds resident budget":"feedback backpressured; retain it and use try_submit_feedback");
}
InputAdmission SimulationSession::try_submit_feedback(const std::vector<GlobalRequest>& input) {
    healthy();
    if(!running_ || !in_feedback_)throw std::logic_error("feedback submission requires this session's feedback event");
    // This is already an asynchronous Host event. It may create a new attempt at
    // the current Tick, but cannot enter the frozen batch that generated it.
    return host_.try_submit(input);
}
void SimulationSession::close_input() {
    outside_execution();healthy();input_closed_=true;
}
void SimulationSession::set_run_limits(RunLimits limits) {
    outside_execution();healthy();
    if(limits.max_tick && *limits.max_tick<events_.now())throw std::invalid_argument("run time ceiling is before the current clock");
    limits_=limits;events_.set_limits(limits_.events); // counters are never reset
}
std::optional<Tick> SimulationSession::next_event_time() {
    outside_execution();return events_.next_time();
}
SessionReport SimulationSession::report(RunStatus status,const std::string& why,bool yielded) {
    return {{status,host_.workload_success(),events_.now(),events_.executed(),host_.activity(),device_.activity(),why},
            input_closed_,input_floor(),accepts_at_floor(),events_.next_time(),input_capacity(),yielded};
}
void SimulationSession::request_yield() {
    healthy();
    if(!running_||!in_feedback_)throw std::logic_error("yield requires this session's feedback callback");
    yield_requested_=true;
}
void SimulationSession::resume_feedback(std::function<void()> callback) {
    outside_execution();healthy();
    if(!feedback_available_||!callback)throw std::logic_error("resume requires an unused feedback yield");
    events_.schedule_at(events_.now(),EventPhase::Arrival,[this,callback=std::move(callback)] {
        FlagScope feedback(in_feedback_);callback();
    });
    feedback_available_=false;
}
SessionReport SimulationSession::advance_until_yield() {
    outside_execution();return drive(std::nullopt);
}
SessionReport SimulationSession::advance_before(Tick before) {
    outside_execution();
    if(before<events_.now() || (before==input_floor() && !accepts_at_floor()))
        throw std::invalid_argument("exclusive pause boundary is already entered or in the past");
    return drive(before);
}
SessionReport SimulationSession::run_to_completion() {
    outside_execution();
    if(!input_closed_)throw std::logic_error("run_to_completion requires closed external input; use advance_before");
    return drive(std::nullopt);
}
SessionReport SimulationSession::drive(std::optional<Tick> before) {
    RuntimeScope timing(host_.runtime_profile(),RuntimeRegion::EventRun);
    if(failure_)return report(failure_->first,failure_->second);
    feedback_available_=false;yield_requested_=false;
    FlagScope execution(running_);
    try {
        start();
        for(;;) {
            const auto next=events_.next_time();
            if(!next && input_closed_) {
                if(host_.activity().drained() && device_.activity().drained())
                    return report(RunStatus::Completed,host_.workload_success()?"All logical work succeeded":"Logical failures recorded; transient work drained");
                return report(RunStatus::Stalled,host_.waiting_reason()+"; input closed with unfinished work and no live event");
            }
            // A normal pause makes a promise about the entire empty interval,
            // not just the timestamp of the last hardware event.
            if(!next || (before && !(*next<*before))) {
                if(!before)return report(RunStatus::WaitingForInput,"No live event; producer must supply input or close");
                const Tick endpoint=*before;
                if(limits_.max_tick && *limits_.max_tick<endpoint) {
                    events_.advance_idle_to(*limits_.max_tick);
                    return report(RunStatus::LimitReached,"Requested horizon exceeds simulated-time ceiling; state retained");
                }
                events_.advance_idle_to(endpoint);
                return report(next?RunStatus::Paused:RunStatus::WaitingForInput,
                    next?"Exclusive pause boundary reached":"No live event; external input remains open");
            }
            if(limits_.max_tick && *limits_.max_tick<*next) {
                events_.advance_idle_to(*limits_.max_tick);
                return report(RunStatus::LimitReached,"Next event exceeds simulated-time ceiling; state retained");
            }
            events_.run_next(); // normal rounds and indivisible deadline settlement
            if(yield_requested_) {
                feedback_available_=true;
                return report(RunStatus::Paused,"Feedback requested a causal handoff; state retained",true);
            }
        }
    } catch(const EventLimitReached& e) { return report(RunStatus::LimitReached,e.what()); }
      catch(const std::invalid_argument& e) { failure_={{RunStatus::ModelError,e.what()}}; }
      catch(const std::exception& e) { failure_={{RunStatus::ImplementationError,e.what()}}; }
      catch(...) { failure_={{RunStatus::ImplementationError,"Nonstandard exception from session callback"}}; }
    return report(failure_->first,failure_->second);
}
} // namespace hbf_eventlab
